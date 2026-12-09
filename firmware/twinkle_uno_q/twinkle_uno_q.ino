/*
 * Twinkle — Physical AI Pediatric Bronchospasm Early-Warning Digital Twin
 * Target MCU: Arduino UNO Q — STM32U585 (3.3 V Logic)
 *
 * STRICT HARDWARE CONFIGURATION (NO BME680 / NO VOC / NO GAS RESISTANCE):
 *   1. 2.2-inch Flex Sensor on A0 (3.3 V voltage divider: 10k/22k + 0.1 uF cap)
 *      -> flex_norm [0.0..1.0], resp_rate [breaths/min]
 *   2. MAX30102 Pulse/Heart-Rate Sensor on I2C D20 (SDA) / D21 (SCL) @ 3.3 V
 *      -> hr_bpm [beats/min]
 *   3. MPU-6050 6-Axis IMU on I2C D20 (SDA) / D21 (SCL) @ 3.3 V
 *      -> motion_energy [g], is_active [bool toddler play filter]
 *
 * Emits locked 9-field JSON packets at 2 Hz (500 ms interval) to Linux MPU
 * (Qualcomm QRB2210) over Serial (115200 baud) / RouterBridge, and receives
 * risk state + outdoor air sync back to drive the 8x13 LED Matrix & RGB LEDs.
 */

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <string.h>

#if defined(__has_include)
  #if __has_include(<Arduino_LED_Matrix.h>)
    #include <Arduino_LED_Matrix.h>
    #define TWINKLE_HAS_LED_MATRIX 1
  #else
    #define TWINKLE_HAS_LED_MATRIX 0
  #endif
  #if __has_include(<Arduino_RouterBridge.h>)
    #include <Arduino_RouterBridge.h>
    #define TWINKLE_HAS_ROUTER_BRIDGE 1
  #else
    #define TWINKLE_HAS_ROUTER_BRIDGE 0
  #endif
#else
  #define TWINKLE_HAS_LED_MATRIX 0
  #define TWINKLE_HAS_ROUTER_BRIDGE 0
#endif

// ---------------------------------------------------------------------------
// Pin & I2C Address Definitions (Arduino UNO Q STM32U585, 3.3 V)
// ---------------------------------------------------------------------------
static const uint8_t PIN_FLEX_SENSOR   = A0;   // 2.2" flex sensor + 10k/22k divider + 0.1uF cap
static const uint8_t I2C_ADDR_MAX30102 = 0x57; // MAX30102 on D20 (SDA) / D21 (SCL)
static const uint8_t I2C_ADDR_MPU6050  = 0x68; // MPU-6050 on D20 (SDA) / D21 (SCL)

// RGB Status LED fallback pin mapping if board variant defines LEDR/LEDG/LEDB or LED_RED/...
#if defined(LEDR) && defined(LEDG) && defined(LEDB)
  #define TWINKLE_HAS_RGB 1
  static const int PIN_RGB_R = LEDR;
  static const int PIN_RGB_G = LEDG;
  static const int PIN_RGB_B = LEDB;
  static const bool RGB_ACTIVE_LOW = true;
#elif defined(LED_RED) && defined(LED_GREEN) && defined(LED_BLUE)
  #define TWINKLE_HAS_RGB 1
  static const int PIN_RGB_R = LED_RED;
  static const int PIN_RGB_G = LED_GREEN;
  static const int PIN_RGB_B = LED_BLUE;
  static const bool RGB_ACTIVE_LOW = true;
#else
  #define TWINKLE_HAS_RGB 0
#endif

// ---------------------------------------------------------------------------
// Sampling & Timing Constants
// ---------------------------------------------------------------------------
static const unsigned long SAMPLE_INTERVAL_MS = 20;   // 50 Hz internal sensor loop
static const unsigned long PACKET_INTERVAL_MS = 500;  // 2 Hz locked JSON output
static const unsigned long MATRIX_ANIM_MS     = 250;  // 4 Hz LED matrix refresh
static const float ADC_MAX_COUNTS             = 4095.0f; // 12-bit STM32U585 ADC (set analogReadResolution(12))

// Toddler Play Motion Filter thresholds (MPU-6050 dynamic g-units)
static const float PLAY_ENTER_THRESHOLD_G = 0.22f;
static const float PLAY_EXIT_THRESHOLD_G  = 0.15f;
static const unsigned long PLAY_HOLD_MS   = 3000;

// ---------------------------------------------------------------------------
// Risk States received from Linux MPU (Qualcomm QRB2210)
// ---------------------------------------------------------------------------
enum RiskLevel {
  RISK_LOW = 0,
  RISK_MODERATE = 1,
  RISK_HIGH = 2
};

static volatile RiskLevel currentRisk = RISK_LOW;

// Outdoor air context synced from Linux Open-Meteo / air_cache.json
// (Initialized to clean baseline until Linux pushes ENV:pm25,o3,humidity)
static float envPm25     = 32.0f;
static float envO3       = 28.0f;
static float envHumidity = 65.0f;

// ---------------------------------------------------------------------------
// Sensor State & Signal Processing
// ---------------------------------------------------------------------------
// 1. Flex Sensor (Chest expansion & breathing rate)
static float flexRawFiltered  = 2048.0f;
static float flexMinTrack     = 1900.0f;
static float flexMaxTrack     = 2300.0f;
static float flexNorm         = 0.44f;
static float flexPrevSmoothed = 0.44f;
static bool  flexRising       = false;
static unsigned long lastBreathPeakMs = 0;
static float respRateBpm      = 24.0f;

// 2. MAX30102 (Heart rate from IR PPG)
static bool  max30102Ready    = false;
static float irDcBaseline     = 50000.0f;
static float irAcPrev         = 0.0f;
static float irAcCurr         = 0.0f;
static bool  ppgRising        = false;
static unsigned long lastBeatMs = 0;
static float hrBpm            = 98.0f;

// 3. MPU-6050 (Motion energy & toddler play flag)
static bool  mpu6050Ready     = false;
static float motionEnergyG    = 0.05f;
static bool  isActivePlay     = false;
static unsigned long lastHighMotionMs = 0;

// Timing trackers
static unsigned long lastSampleMs = 0;
static unsigned long lastPacketMs = 0;
static unsigned long lastMatrixMs = 0;
static uint8_t animPhase          = 0;
static char rxLineBuf[160];
static size_t rxLineLen           = 0;

#if TWINKLE_HAS_LED_MATRIX
Arduino_LED_Matrix ledMatrix;
static uint8_t matrixFrame[104]; // 8 rows x 13 cols
#endif

// ---------------------------------------------------------------------------
// Low-level I2C Helpers
// ---------------------------------------------------------------------------
static bool i2cWriteReg(uint8_t addr, uint8_t reg, uint8_t val) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(val);
  return (Wire.endTransmission() == 0);
}

static bool i2cReadRegs(uint8_t addr, uint8_t startReg, uint8_t *buf, size_t len) {
  Wire.beginTransmission(addr);
  Wire.write(startReg);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  size_t got = Wire.requestFrom(addr, (uint8_t)len);
  if (got != len) {
    return false;
  }
  for (size_t i = 0; i < len; ++i) {
    buf[i] = Wire.read();
  }
  return true;
}

// ---------------------------------------------------------------------------
// Sensor Initializers (ONLY Flex A0, MAX30102, MPU-6050)
// ---------------------------------------------------------------------------
static void initFlexSensor() {
  pinMode(PIN_FLEX_SENSOR, INPUT);
  analogReadResolution(12);
  int v = analogRead(PIN_FLEX_SENSOR);
  flexRawFiltered = (float)v;
  flexMinTrack = (float)v - 120.0f;
  flexMaxTrack = (float)v + 120.0f;
}

static void initMPU6050() {
  uint8_t whoami = 0;
  if (!i2cReadRegs(I2C_ADDR_MPU6050, 0x75, &whoami, 1)) {
    mpu6050Ready = false;
    return;
  }
  // Wake MPU-6050 (PWR_MGMT_1 = 0x00), +/- 2g accel (ACCEL_CONFIG = 0x00), DLPF ~21 Hz (CONFIG = 0x04)
  bool ok = i2cWriteReg(I2C_ADDR_MPU6050, 0x6B, 0x00);
  ok &= i2cWriteReg(I2C_ADDR_MPU6050, 0x1A, 0x04);
  ok &= i2cWriteReg(I2C_ADDR_MPU6050, 0x1C, 0x00);
  mpu6050Ready = ok;
}

static void initMAX30102() {
  uint8_t partId = 0;
  if (!i2cReadRegs(I2C_ADDR_MAX30102, 0xFF, &partId, 1)) {
    max30102Ready = false;
    return;
  }
  // Soft reset
  i2cWriteReg(I2C_ADDR_MAX30102, 0x09, 0x40);
  delay(20);
  // FIFO config: sample avg = 4, rollover = 1
  i2cWriteReg(I2C_ADDR_MAX30102, 0x08, 0x50);
  // Mode config: SpO2 / HR dual-LED mode (0x03)
  i2cWriteReg(I2C_ADDR_MAX30102, 0x09, 0x03);
  // SpO2 config: ADC range 4096nA (0x20), 100 sps (0x04), 411us pulse width (0x03) -> 0x27
  i2cWriteReg(I2C_ADDR_MAX30102, 0x0A, 0x27);
  // LED1 (Red) & LED2 (IR) pulse amplitude (~7 mA safe for pediatric wearable)
  i2cWriteReg(I2C_ADDR_MAX30102, 0x0C, 0x24);
  i2cWriteReg(I2C_ADDR_MAX30102, 0x0D, 0x24);
  // Clear FIFO pointers
  i2cWriteReg(I2C_ADDR_MAX30102, 0x04, 0x00);
  i2cWriteReg(I2C_ADDR_MAX30102, 0x05, 0x00);
  i2cWriteReg(I2C_ADDR_MAX30102, 0x06, 0x00);
  max30102Ready = true;
}

// ---------------------------------------------------------------------------
// Sensor Samplers (50 Hz)
// ---------------------------------------------------------------------------
static void sampleFlexSensor(unsigned long nowMs) {
  int raw = analogRead(PIN_FLEX_SENSOR);
  flexRawFiltered = 0.80f * flexRawFiltered + 0.20f * (float)raw;

  // Adaptive envelope tracking with slow decay so chest band fits different postures
  if (flexRawFiltered < flexMinTrack) {
    flexMinTrack = flexRawFiltered;
  } else {
    flexMinTrack += 0.15f;
  }
  if (flexRawFiltered > flexMaxTrack) {
    flexMaxTrack = flexRawFiltered;
  } else {
    flexMaxTrack -= 0.15f;
  }

  float span = flexMaxTrack - flexMinTrack;
  if (span < 40.0f) {
    span = 40.0f; // Prevent noise amplification during flat baseline
  }

  float norm = (flexRawFiltered - flexMinTrack) / span;
  if (norm < 0.0f) norm = 0.0f;
  if (norm > 1.0f) norm = 1.0f;
  flexNorm = norm;

  // Breath peak detection on smoothed normalized chest expansion
  float slope = flexNorm - flexPrevSmoothed;
  if (slope > 0.015f) {
    flexRising = true;
  } else if (flexRising && slope < -0.015f && flexNorm > 0.55f) {
    flexRising = false;
    if (lastBreathPeakMs > 0) {
      unsigned long dt = nowMs - lastBreathPeakMs;
      // Valid pediatric respiratory period: 850 ms (~70 bpm) to 6000 ms (10 bpm)
      if (dt >= 850 && dt <= 6000) {
        float instantRr = 60000.0f / (float)dt;
        respRateBpm = 0.70f * respRateBpm + 0.30f * instantRr;
      }
    }
    lastBreathPeakMs = nowMs;
  }
  flexPrevSmoothed = flexNorm;
}

static void sampleMPU6050(unsigned long nowMs) {
  if (!mpu6050Ready) {
    return;
  }
  uint8_t buf[6];
  if (!i2cReadRegs(I2C_ADDR_MPU6050, 0x3B, buf, 6)) {
    return;
  }
  int16_t axRaw = (int16_t)((buf[0] << 8) | buf[1]);
  int16_t ayRaw = (int16_t)((buf[2] << 8) | buf[3]);
  int16_t azRaw = (int16_t)((buf[4] << 8) | buf[5]);

  // +/- 2g scale: 16384 LSB/g
  float ax = (float)axRaw / 16384.0f;
  float ay = (float)ayRaw / 16384.0f;
  float az = (float)azRaw / 16384.0f;

  float mag = sqrtf(ax * ax + ay * ay + az * az);
  float dynAccel = fabsf(mag - 1.0f);

  motionEnergyG = 0.85f * motionEnergyG + 0.15f * dynAccel;

  // Hysteresis toddler play filter
  if (motionEnergyG >= PLAY_ENTER_THRESHOLD_G) {
    isActivePlay = true;
    lastHighMotionMs = nowMs;
  } else if (isActivePlay && motionEnergyG < PLAY_EXIT_THRESHOLD_G) {
    if (nowMs - lastHighMotionMs >= PLAY_HOLD_MS) {
      isActivePlay = false;
    }
  }
}

static void sampleMAX30102(unsigned long nowMs) {
  if (!max30102Ready) {
    return;
  }
  uint8_t wrPtr = 0, rdPtr = 0;
  if (!i2cReadRegs(I2C_ADDR_MAX30102, 0x04, &wrPtr, 1)) return;
  if (!i2cReadRegs(I2C_ADDR_MAX30102, 0x06, &rdPtr, 1)) return;

  uint8_t available = (uint8_t)((wrPtr - rdPtr) & 0x1F);
  if (available == 0) {
    return;
  }
  if (available > 4) available = 4;

  for (uint8_t s = 0; s < available; ++s) {
    uint8_t fifo[6];
    if (!i2cReadRegs(I2C_ADDR_MAX30102, 0x07, fifo, 6)) {
      break;
    }
    // Bytes 0..2 = Red, Bytes 3..5 = IR (18-bit)
    uint32_t irSample = (((uint32_t)fifo[3] << 16) | ((uint32_t)fifo[4] << 8) | fifo[5]) & 0x03FFFFUL;
    if (irSample < 5000UL) {
      // Sensor not seated on skin yet; hold last valid HR
      continue;
    }

    irDcBaseline = 0.95f * irDcBaseline + 0.05f * (float)irSample;
    float ac = (float)irSample - irDcBaseline;
    irAcCurr = 0.65f * irAcCurr + 0.35f * ac;

    // Peak detector for pediatric HR (55-200 bpm -> 300-1100 ms)
    if (irAcCurr > irAcPrev && irAcCurr > 18.0f) {
      ppgRising = true;
    } else if (ppgRising && irAcCurr < irAcPrev) {
      ppgRising = false;
      if (lastBeatMs > 0) {
        unsigned long ibi = nowMs - lastBeatMs;
        if (ibi >= 300 && ibi <= 1100) {
          float instantHr = 60000.0f / (float)ibi;
          hrBpm = 0.75f * hrBpm + 0.25f * instantHr;
        }
      }
      lastBeatMs = nowMs;
    }
    irAcPrev = irAcCurr;
  }
}

// ---------------------------------------------------------------------------
// 8x13 LED Matrix & RGB Status LED Indicators
// ---------------------------------------------------------------------------
static void setRgbColor(bool r, bool g, bool b) {
#if TWINKLE_HAS_RGB
  auto writeLed = [](int pin, bool on) {
    if (RGB_ACTIVE_LOW) {
      digitalWrite(pin, on ? LOW : HIGH);
    } else {
      digitalWrite(pin, on ? HIGH : LOW);
    }
  };
  writeLed(PIN_RGB_R, r);
  writeLed(PIN_RGB_G, g);
  writeLed(PIN_RGB_B, b);
#else
  (void)r; (void)g; (void)b;
#endif
}

static void updateVisualIndicators() {
  animPhase = (animPhase + 1) & 0x07;

  // RGB LED priority: Play-filter blue blink if active during low/moderate, else risk color
  if (currentRisk == RISK_HIGH) {
    setRgbColor((animPhase % 2) == 0, false, false); // Urgent flashing Red
  } else if (isActivePlay && (animPhase % 4) == 0) {
    setRgbColor(false, false, true); // Brief Blue pulse indicating toddler play filter active
  } else if (currentRisk == RISK_MODERATE) {
    setRgbColor(true, true, false); // Amber
  } else {
    setRgbColor(false, true, false); // Calm Green
  }

#if TWINKLE_HAS_LED_MATRIX
  memset(matrixFrame, 0, sizeof(matrixFrame));
  auto setPx = [](int row, int col, uint8_t val) {
    if (row >= 0 && row < 8 && col >= 0 && col < 13) {
      matrixFrame[row * 13 + col] = val;
    }
  };

  if (currentRisk == RISK_LOW) {
    // Twinkling star + gentle breathing bar on bottom row
    const int cx = 6, cy = 3;
    setPx(cy, cx, 1);
    if ((animPhase % 2) == 0) {
      setPx(cy - 1, cx, 1); setPx(cy + 1, cx, 1);
      setPx(cy, cx - 1, 1); setPx(cy, cx + 1, 1);
    } else {
      setPx(cy - 2, cx, 1); setPx(cy + 2, cx, 1);
      setPx(cy, cx - 2, 1); setPx(cy, cx + 2, 1);
    }
    int barCols = (int)(flexNorm * 12.0f);
    for (int c = 0; c <= barCols; ++c) setPx(7, c, 1);
  } else if (currentRisk == RISK_MODERATE) {
    // Pulsing caution diamond
    uint8_t on = (animPhase % 2 == 0) ? 1 : 0;
    for (int d = 0; d <= 3; ++d) {
      setPx(3 - d, 6 - (3 - d), on);
      setPx(3 - d, 6 + (3 - d), on);
      setPx(4 + d, 6 - (3 - d), on);
      setPx(4 + d, 6 + (3 - d), on);
    }
  } else {
    // RISK_HIGH: Flashing urgent '!' + border frame
    bool blink = (animPhase % 2) == 0;
    if (blink) {
      for (int c = 0; c < 13; ++c) { setPx(0, c, 1); setPx(7, c, 1); }
      for (int r = 0; r < 8; ++r)  { setPx(r, 0, 1); setPx(r, 12, 1); }
    }
    for (int r = 1; r <= 4; ++r) { setPx(r, 6, 1); }
    setPx(6, 6, 1);
  }

  // Corner indicator for toddler play filter (is_active == true)
  if (isActivePlay) {
    setPx(0, 12, 1);
    setPx(0, 11, 1);
  }

  ledMatrix.draw(matrixFrame);
#endif
}

// ---------------------------------------------------------------------------
// Incoming Command Parser (Linux MPU -> MCU)
// Accepts:
//   RISK:LOW | RISK:MODERATE | RISK:HIGH
//   ENV:32.0,28.0,65.0
// ---------------------------------------------------------------------------
static void processIncomingCommand(const char *line) {
  if (strncmp(line, "RISK:HIGH", 9) == 0) {
    currentRisk = RISK_HIGH;
  } else if (strncmp(line, "RISK:MODERATE", 13) == 0) {
    currentRisk = RISK_MODERATE;
  } else if (strncmp(line, "RISK:LOW", 8) == 0) {
    currentRisk = RISK_LOW;
  } else if (strncmp(line, "ENV:", 4) == 0) {
    float p = envPm25, o = envO3, h = envHumidity;
    if (sscanf(line + 4, "%f,%f,%f", &p, &o, &h) == 3) {
      envPm25 = p;
      envO3 = o;
      envHumidity = h;
    }
  }
}

static void pollCommands() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (rxLineLen > 0) {
        rxLineBuf[rxLineLen] = '\0';
        processIncomingCommand(rxLineBuf);
        rxLineLen = 0;
      }
    } else if (rxLineLen < sizeof(rxLineBuf) - 1) {
      rxLineBuf[rxLineLen++] = c;
    }
  }
}

// ---------------------------------------------------------------------------
// Locked 9-Field JSON Packet Emitter (~2 Hz)
// ---------------------------------------------------------------------------
static void emitLockedJsonPacket(unsigned long nowMs) {
  char jsonBuf[240];
  snprintf(
    jsonBuf,
    sizeof(jsonBuf),
    "{\"ts_ms\":%lu,\"flex_norm\":%.2f,\"resp_rate\":%.1f,\"hr_bpm\":%.1f,"
    "\"motion_energy\":%.2f,\"is_active\":%s,\"pm25\":%.1f,\"o3\":%.1f,\"humidity\":%.1f}",
    nowMs,
    (double)flexNorm,
    (double)respRateBpm,
    (double)hrBpm,
    (double)motionEnergyG,
    isActivePlay ? "true" : "false",
    (double)envPm25,
    (double)envO3,
    (double)envHumidity
  );

  Serial.println(jsonBuf);

#if TWINKLE_HAS_ROUTER_BRIDGE
  Bridge.notify("twinkle_packet", String(jsonBuf));
#endif
}

// ---------------------------------------------------------------------------
// Arduino Lifecycle
// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  Wire.begin();          // D20 (SDA) / D21 (SCL) at 3.3 V on Arduino UNO Q
  Wire.setClock(400000); // 400 kHz Fast Mode I2C

#if TWINKLE_HAS_RGB
  pinMode(PIN_RGB_R, OUTPUT);
  pinMode(PIN_RGB_G, OUTPUT);
  pinMode(PIN_RGB_B, OUTPUT);
  setRgbColor(false, true, false);
#endif

#if TWINKLE_HAS_LED_MATRIX
  ledMatrix.begin();
#endif

#if TWINKLE_HAS_ROUTER_BRIDGE
  Bridge.begin();
  Bridge.provide("set_risk_state", [](String cmd) {
    processIncomingCommand(cmd.c_str());
  });
#endif

  initFlexSensor();
  initMPU6050();
  initMAX30102();

  unsigned long nowMs = millis();
  lastSampleMs = nowMs;
  lastPacketMs = nowMs;
  lastMatrixMs = nowMs;
}

void loop() {
  unsigned long nowMs = millis();

  pollCommands();

  if (nowMs - lastSampleMs >= SAMPLE_INTERVAL_MS) {
    lastSampleMs = nowMs;
    sampleFlexSensor(nowMs);
    sampleMPU6050(nowMs);
    sampleMAX30102(nowMs);
  }

  if (nowMs - lastPacketMs >= PACKET_INTERVAL_MS) {
    lastPacketMs = nowMs;
    emitLockedJsonPacket(nowMs);
  }

  if (nowMs - lastMatrixMs >= MATRIX_ANIM_MS) {
    lastMatrixMs = nowMs;
    updateVisualIndicators();
  }
}
