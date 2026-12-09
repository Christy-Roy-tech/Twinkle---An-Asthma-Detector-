/*
 * Twinkle — Physical AI Pediatric Bronchospasm Early-Warning Digital Twin
 * Target MCU: Arduino UNO Q — STM32U585 (3.3 V Logic)
 *
 * STRICT 3-SENSOR HARDWARE CONFIGURATION (Outdoor Air via Open-Meteo / Cache):
 *   1. 2.2-inch Flex Sensor on A0 (3.3 V divider with 10k pull-down + 0.1 uF cap)
 *      -> flex_norm [0.0..1.0], resp_rate [breaths/min]
 *   2. MAX30102 Pulse/SpO2 Sensor on I2C D20 (SDA) / D21 (SCL) @ 3.3 V (0x57)
 *      -> hr_bpm [beats/min], spo2_est [% screening trend]
 *   3. MPU-6050 6-Axis IMU on I2C D20 (SDA) / D21 (SCL) @ 3.3 V (0x68)
 *      -> motion_energy [g], is_active [bool play filter], 25 Hz raw batches for PCA RR
 *
 * Streams locked 9-field JSON packets at 2 Hz (500 ms) + compact 5-sample IMU/flex
 * batches at 5 Hz (200 ms) to Qualcomm QRB2210 Linux MPU over Arduino_RouterBridge
 * (or Serial fallback), and receives RISK:* / ENV:* commands to drive the 8x13
 * LED Matrix and status LEDs.
 */

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(ARDUINO_UNO_Q) || defined(ARDUINO_ARCH_ZEPHYR)
  #include <Arduino_LED_Matrix.h>
  #include <Arduino_RouterBridge.h>
  #define TWINKLE_HAS_LED_MATRIX 1
  #define TWINKLE_HAS_ROUTER_BRIDGE 1
#else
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
#endif

// ---------------------------------------------------------------------------
// Pin & I2C Address Definitions (Arduino UNO Q STM32U585, 3.3 V)
// ---------------------------------------------------------------------------
static const uint8_t PIN_FLEX_SENSOR   = A0;   // 2.2" flex sensor + 10k pull-down + 0.1uF cap
static const uint8_t I2C_ADDR_MAX30102 = 0x57; // MAX30102 on I2C
static uint8_t       mpuI2cAddr        = 0x68; // MPU-6050 (auto-probes 0x68 / 0x69)
static TwoWire      *mpuBus            = &Wire;
static TwoWire      *maxBus            = &Wire;

// RGB Status LED fallback pin mapping
#if defined(LED3_R) && defined(LED3_G) && defined(LED3_B)
  #define TWINKLE_HAS_RGB 1
  static const int PIN_RGB_R = LED3_R;
  static const int PIN_RGB_G = LED3_G;
  static const int PIN_RGB_B = LED3_B;
  static const bool RGB_ACTIVE_LOW = true;
#elif defined(LEDR) && defined(LEDG) && defined(LEDB)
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
static const uint32_t SAMPLE_INTERVAL_US = 20000UL; // 50 Hz internal sensor loop
static const uint32_t PACKET_INTERVAL_MS = 500UL;   // 2 Hz locked JSON output
static const uint32_t MATRIX_ANIM_MS     = 250UL;   // 4 Hz LED matrix refresh
static const uint32_t MAX_FIFO_STEP_MS   = 40UL;    // 100 sps / avg 4 = 25 Hz FIFO

// Toddler Play Motion Filter thresholds (MPU-6050 dynamic g-units)
static const float PLAY_ENTER_THRESHOLD_G = 0.22f;
static const float PLAY_EXIT_THRESHOLD_G  = 0.15f;
static const uint32_t PLAY_HOLD_MS        = 3000UL;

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
static float envPm25     = 32.0f;
static float envO3       = 28.0f;
static float envHumidity = 65.0f;

// ---------------------------------------------------------------------------
// Sensor State & Signal Processing
// ---------------------------------------------------------------------------
// 1. Flex Sensor (Chest expansion & breathing rate)
static int   flexLastRaw      = 1200;
static float flexRawFiltered  = 1200.0f;
static float flexMinTrack     = 1080.0f;
static float flexMaxTrack     = 1320.0f;
static float flexNorm         = 0.44f;
static float flexPrevSmoothed = 0.44f;
static bool  flexRising       = false;
static uint32_t lastBreathPeakMs = 0;
static float respRateBpm      = 24.0f;

// 2. MAX30102 (Heart rate & uncalibrated SpO2 screening trend from Red + IR PPG)
static bool  max30102Ready    = false;
static bool  fingerDetected   = false;
static float irDcBaseline     = 50000.0f;
static float redDcBaseline    = 50000.0f;
static float irAcPrev         = 0.0f;
static float irAcCurr         = 0.0f;
static float irAcSqSum        = 0.0f;
static float redAcSqSum       = 0.0f;
static uint8_t spo2SampleCnt  = 0;
static bool  ppgRising        = false;
static uint32_t maxSampleMs   = 0;
static uint32_t lastBeatMs    = 0;
static float hrBpm            = 98.0f;
static float spo2Est          = 98.0f;

// 3. MPU-6050 (Motion energy, toddler play flag & 25 Hz batching)
static bool  mpu6050Ready     = false;
static int16_t lastAxRaw      = 0;
static int16_t lastAyRaw      = 0;
static int16_t lastAzRaw      = 16384;
static float motionEnergyG    = 0.05f;
static bool  isActivePlay     = false;
static uint32_t lastHighMotionMs = 0;

// 25 Hz raw batch buffer (every 2nd 50 Hz tick -> 5 samples sent every 200 ms)
static char rawBatchBuf[200];
static size_t rawBatchLen     = 0;
static uint8_t rawBatchCount  = 0;
static uint8_t sampleSubDiv   = 0;

// Timing trackers
static uint32_t nextSampleUs  = 0;
static uint32_t lastPacketMs  = 0;
static uint32_t lastMatrixMs  = 0;
static uint32_t lastRetryMs   = 0;
static uint8_t animPhase      = 0;

#if !TWINKLE_HAS_ROUTER_BRIDGE
static char rxLineBuf[160];
static size_t rxLineLen       = 0;
#endif

#if TWINKLE_HAS_LED_MATRIX
Arduino_LED_Matrix ledMatrix;
static uint8_t matrixFrame[104]; // 8 rows x 13 cols (0/1 for loadPixels)
#endif

// ---------------------------------------------------------------------------
// Low-level I2C Helpers
// ---------------------------------------------------------------------------
static bool i2cWriteReg(TwoWire *bus, uint8_t addr, uint8_t reg, uint8_t val) {
  bus->beginTransmission(addr);
  bus->write(reg);
  bus->write(val);
  return (bus->endTransmission() == 0);
}

static bool i2cReadRegs(TwoWire *bus, uint8_t addr, uint8_t startReg, uint8_t *buf, size_t len) {
  bus->beginTransmission(addr);
  bus->write(startReg);
  if (bus->endTransmission(false) != 0) {
    return false;
  }
  size_t got = bus->requestFrom((int)addr, (int)len);
  if (got != len) {
    return false;
  }
  for (size_t i = 0; i < len; ++i) {
    buf[i] = (uint8_t)bus->read();
  }
  return true;
}

static bool i2cProbe(TwoWire *bus, uint8_t addr) {
  bus->beginTransmission(addr);
  return (bus->endTransmission() == 0);
}

// ---------------------------------------------------------------------------
// Sensor Initializers (ONLY Flex A0, MAX30102, MPU-6050)
// ---------------------------------------------------------------------------
static void initFlexSensor() {
  pinMode(PIN_FLEX_SENSOR, INPUT);
  analogReadResolution(12);
  int v = analogRead(PIN_FLEX_SENSOR);
  flexLastRaw = v;
  flexRawFiltered = (float)v;
  flexMinTrack = (float)v - 80.0f;
  flexMaxTrack = (float)v + 80.0f;
}

static void initMPU6050() {
  TwoWire *candidates[] = {
    &Wire,
#if DT_NODE_HAS_PROP(DT_PATH(zephyr_user), i2cs) && (DT_PROP_LEN(DT_PATH(zephyr_user), i2cs) > 2)
    &Wire2,
#endif
#if DT_NODE_HAS_PROP(DT_PATH(zephyr_user), i2cs) && (DT_PROP_LEN(DT_PATH(zephyr_user), i2cs) > 1)
    &Wire1,
#endif
  };
  const uint8_t addrs[] = {0x68, 0x69};
  for (size_t b = 0; b < sizeof(candidates) / sizeof(candidates[0]); ++b) {
    for (size_t a = 0; a < 2; ++a) {
      uint8_t whoami = 0;
      if (i2cProbe(candidates[b], addrs[a]) && i2cReadRegs(candidates[b], addrs[a], 0x75, &whoami, 1)) {
        mpuBus = candidates[b];
        mpuI2cAddr = addrs[a];
        bool ok = i2cWriteReg(mpuBus, mpuI2cAddr, 0x6B, 0x01);
        delay(20);
        ok &= i2cWriteReg(mpuBus, mpuI2cAddr, 0x1A, 0x04);
        ok &= i2cWriteReg(mpuBus, mpuI2cAddr, 0x1C, 0x00);
        mpu6050Ready = ok;
        return;
      }
    }
  }
  mpu6050Ready = false;
}

static void initMAX30102() {
  TwoWire *candidates[] = {
    &Wire,
#if DT_NODE_HAS_PROP(DT_PATH(zephyr_user), i2cs) && (DT_PROP_LEN(DT_PATH(zephyr_user), i2cs) > 2)
    &Wire2,
#endif
#if DT_NODE_HAS_PROP(DT_PATH(zephyr_user), i2cs) && (DT_PROP_LEN(DT_PATH(zephyr_user), i2cs) > 1)
    &Wire1,
#endif
  };
  for (size_t b = 0; b < sizeof(candidates) / sizeof(candidates[0]); ++b) {
    uint8_t partId = 0;
    if (i2cProbe(candidates[b], I2C_ADDR_MAX30102) && i2cReadRegs(candidates[b], I2C_ADDR_MAX30102, 0xFF, &partId, 1)) {
      maxBus = candidates[b];
      i2cWriteReg(maxBus, I2C_ADDR_MAX30102, 0x09, 0x40);
      delay(20);
      i2cWriteReg(maxBus, I2C_ADDR_MAX30102, 0x08, 0x50);
      i2cWriteReg(maxBus, I2C_ADDR_MAX30102, 0x09, 0x03);
      i2cWriteReg(maxBus, I2C_ADDR_MAX30102, 0x0A, 0x27);
      i2cWriteReg(maxBus, I2C_ADDR_MAX30102, 0x0C, 0x24);
      i2cWriteReg(maxBus, I2C_ADDR_MAX30102, 0x0D, 0x24);
      i2cWriteReg(maxBus, I2C_ADDR_MAX30102, 0x04, 0x00);
      i2cWriteReg(maxBus, I2C_ADDR_MAX30102, 0x05, 0x00);
      i2cWriteReg(maxBus, I2C_ADDR_MAX30102, 0x06, 0x00);
      maxSampleMs = millis();
      max30102Ready = true;
      return;
    }
  }
  max30102Ready = false;
}

// ---------------------------------------------------------------------------
// Sensor Samplers (50 Hz)
// ---------------------------------------------------------------------------
static void sampleFlexSensor(uint32_t nowMs) {
  int raw = analogRead(PIN_FLEX_SENSOR);
  flexLastRaw = raw;
  flexRawFiltered = 0.80f * flexRawFiltered + 0.20f * (float)raw;

  // Adaptive envelope tracking with slow decay for 10k flex divider
  if (flexRawFiltered < flexMinTrack) {
    flexMinTrack = flexRawFiltered;
  } else {
    flexMinTrack += 0.12f;
  }
  if (flexRawFiltered > flexMaxTrack) {
    flexMaxTrack = flexRawFiltered;
  } else {
    flexMaxTrack -= 0.12f;
  }

  float rawSpan = flexMaxTrack - flexMinTrack;
  float span = (rawSpan < 100.0f) ? 100.0f : rawSpan;

  float norm = (flexRawFiltered - flexMinTrack) / span;
  if (norm < 0.0f) norm = 0.0f;
  if (norm > 1.0f) norm = 1.0f;
  flexNorm = norm;

  // Only count breaths when chest excursion exceeds noise floor (~90 counts on 12-bit ADC)
  float slope = flexNorm - flexPrevSmoothed;
  if (rawSpan >= 90.0f) {
    if (slope > 0.015f) {
      flexRising = true;
    } else if (flexRising && slope < -0.015f && flexNorm > 0.55f) {
      flexRising = false;
      if (lastBreathPeakMs > 0) {
        uint32_t dt = nowMs - lastBreathPeakMs;
        // Valid pediatric respiratory period: 850 ms (~70 bpm) to 6000 ms (10 bpm)
        if (dt >= 850UL && dt <= 6000UL) {
          float instantRr = 60000.0f / (float)dt;
          respRateBpm = 0.70f * respRateBpm + 0.30f * instantRr;
        }
      }
      lastBreathPeakMs = nowMs;
    }
  } else {
    flexRising = false;
  }
  flexPrevSmoothed = flexNorm;
}

static void sampleMPU6050(uint32_t nowMs) {
  if (!mpu6050Ready) {
    return;
  }
  uint8_t buf[6];
  if (!i2cReadRegs(mpuBus, mpuI2cAddr, 0x3B, buf, 6)) {
    return;
  }
  lastAxRaw = (int16_t)((buf[0] << 8) | buf[1]);
  lastAyRaw = (int16_t)((buf[2] << 8) | buf[3]);
  lastAzRaw = (int16_t)((buf[4] << 8) | buf[5]);

  // +/- 2g scale: 16384 LSB/g
  float ax = (float)lastAxRaw / 16384.0f;
  float ay = (float)lastAyRaw / 16384.0f;
  float az = (float)lastAzRaw / 16384.0f;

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

static void sampleMAX30102(uint32_t nowMs) {
  if (!max30102Ready) {
    return;
  }
  uint8_t wrPtr = 0, rdPtr = 0;
  if (!i2cReadRegs(maxBus, I2C_ADDR_MAX30102, 0x04, &wrPtr, 1)) return;
  if (!i2cReadRegs(maxBus, I2C_ADDR_MAX30102, 0x06, &rdPtr, 1)) return;

  uint8_t available = (uint8_t)((wrPtr - rdPtr) & 0x1F);
  if (available == 0) {
    return;
  }
  if (available > 4) available = 4;

  // Keep FIFO sample timestamps monotonically advancing at ~40 ms/sample
  uint32_t baseMs = nowMs - (uint32_t)(available - 1) * MAX_FIFO_STEP_MS;
  if ((int32_t)(baseMs - maxSampleMs) > 0) {
    maxSampleMs = baseMs;
  }

  for (uint8_t s = 0; s < available; ++s) {
    uint8_t fifo[6];
    if (!i2cReadRegs(maxBus, I2C_ADDR_MAX30102, 0x07, fifo, 6)) {
      break;
    }
    maxSampleMs += MAX_FIFO_STEP_MS;
    if ((int32_t)(maxSampleMs - nowMs) > 0) {
      maxSampleMs = nowMs;
    }

    uint32_t redSample = (((uint32_t)fifo[0] << 16) | ((uint32_t)fifo[1] << 8) | fifo[2]) & 0x03FFFFUL;
    uint32_t irSample  = (((uint32_t)fifo[3] << 16) | ((uint32_t)fifo[4] << 8) | fifo[5]) & 0x03FFFFUL;

    if (irSample < 10000UL) {
      fingerDetected = false;
      ppgRising = false;
      spo2SampleCnt = 0;
      irAcSqSum = 0.0f;
      redAcSqSum = 0.0f;
      continue;
    }
    fingerDetected = true;

    irDcBaseline  = 0.95f * irDcBaseline  + 0.05f * (float)irSample;
    redDcBaseline = 0.95f * redDcBaseline + 0.05f * (float)redSample;

    float irAc  = (float)irSample  - irDcBaseline;
    float redAc = (float)redSample - redDcBaseline;
    irAcCurr = 0.65f * irAcCurr + 0.35f * irAc;

    irAcSqSum  += irAc  * irAc;
    redAcSqSum += redAc * redAc;
    spo2SampleCnt++;
    if (spo2SampleCnt >= 25) { // ~1 second RMS ratio update
      float irRms  = sqrtf(irAcSqSum / 25.0f);
      float redRms = sqrtf(redAcSqSum / 25.0f);
      if (irRms > 5.0f && irDcBaseline > 1000.0f && redDcBaseline > 1000.0f) {
        float ratio = (redRms / redDcBaseline) / (irRms / irDcBaseline);
        float est = 110.0f - 25.0f * ratio;
        if (est < 70.0f) est = 70.0f;
        if (est > 100.0f) est = 100.0f;
        spo2Est = 0.70f * spo2Est + 0.30f * est;
      }
      spo2SampleCnt = 0;
      irAcSqSum = 0.0f;
      redAcSqSum = 0.0f;
    }

    // Peak detector for pediatric HR (55-200 bpm -> 300-1100 ms)
    if (irAcCurr > irAcPrev && irAcCurr > 18.0f) {
      ppgRising = true;
    } else if (ppgRising && irAcCurr < irAcPrev) {
      ppgRising = false;
      if (lastBeatMs > 0 && (int32_t)(maxSampleMs - lastBeatMs) > 0) {
        uint32_t ibi = maxSampleMs - lastBeatMs;
        if (ibi >= 300UL && ibi <= 1100UL) {
          float instantHr = 60000.0f / (float)ibi;
          hrBpm = 0.75f * hrBpm + 0.25f * instantHr;
        }
      }
      lastBeatMs = maxSampleMs;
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

  if (currentRisk == RISK_HIGH) {
    setRgbColor((animPhase % 2) == 0, false, false);
  } else if (isActivePlay && (animPhase % 4) == 0) {
    setRgbColor(false, false, true);
  } else if (currentRisk == RISK_MODERATE) {
    setRgbColor(true, true, false);
  } else {
    setRgbColor(false, true, false);
  }

#if TWINKLE_HAS_LED_MATRIX
  memset(matrixFrame, 0, sizeof(matrixFrame));
  auto setPx = [](int row, int col, uint8_t val) {
    if (row >= 0 && row < 8 && col >= 0 && col < 13) {
      matrixFrame[row * 13 + col] = val;
    }
  };

  if (currentRisk == RISK_LOW) {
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
    uint8_t on = (animPhase % 2 == 0) ? 1 : 0;
    for (int d = 0; d <= 3; ++d) {
      setPx(3 - d, 6 - (3 - d), on);
      setPx(3 - d, 6 + (3 - d), on);
      setPx(4 + d, 6 - (3 - d), on);
      setPx(4 + d, 6 + (3 - d), on);
    }
  } else {
    bool blink = (animPhase % 2) == 0;
    if (blink) {
      for (int c = 0; c < 13; ++c) { setPx(0, c, 1); setPx(7, c, 1); }
      for (int r = 0; r < 8; ++r)  { setPx(r, 0, 1); setPx(r, 12, 1); }
    }
    for (int r = 1; r <= 4; ++r) { setPx(r, 6, 1); }
    setPx(6, 6, 1);
  }

  if (isActivePlay) {
    setPx(0, 12, 1);
    setPx(0, 11, 1);
  }

  ledMatrix.loadPixels(matrixFrame, sizeof(matrixFrame));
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

#if TWINKLE_HAS_ROUTER_BRIDGE
static void handleRiskStateCommand(String cmd) {
  processIncomingCommand(cmd.c_str());
}
#else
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
#endif

// ---------------------------------------------------------------------------
// Packet Emitters: 5 Hz IMU+Flex Batch & 2 Hz Locked JSON Packet
// ---------------------------------------------------------------------------
static void queueRawBatchSample(uint32_t nowMs) {
#if TWINKLE_HAS_ROUTER_BRIDGE
  sampleSubDiv ^= 1;
  if (sampleSubDiv != 0) {
    return; // downsample 50 Hz -> 25 Hz for lightweight Bridge transport
  }
  int written = snprintf(
    rawBatchBuf + rawBatchLen,
    sizeof(rawBatchBuf) - rawBatchLen,
    "%s%lu,%d,%d,%d,%d",
    (rawBatchCount > 0) ? ";" : "",
    (unsigned long)nowMs,
    (int)lastAxRaw,
    (int)lastAyRaw,
    (int)lastAzRaw,
    (int)flexLastRaw
  );
  if (written > 0 && rawBatchLen + (size_t)written < sizeof(rawBatchBuf)) {
    rawBatchLen += (size_t)written;
    rawBatchCount++;
  }
  if (rawBatchCount >= 5) {
    Bridge.notify("imu_flex_batch", String(rawBatchBuf));
    rawBatchLen = 0;
    rawBatchCount = 0;
  }
#else
  (void)nowMs;
#endif
}

static void emitLockedJsonPacket(uint32_t nowMs) {
  char jsonBuf[280];
  snprintf(
    jsonBuf,
    sizeof(jsonBuf),
    "{\"ts_ms\":%lu,\"flex_norm\":%.2f,\"resp_rate\":%.1f,\"hr_bpm\":%.1f,"
    "\"motion_energy\":%.2f,\"is_active\":%s,\"pm25\":%.1f,\"o3\":%.1f,\"humidity\":%.1f,"
    "\"spo2_est\":%.1f,\"finger_ok\":%s,\"mpu_ok\":%s,\"max_ok\":%s}",
    (unsigned long)nowMs,
    (double)flexNorm,
    (double)respRateBpm,
    (double)hrBpm,
    (double)motionEnergyG,
    isActivePlay ? "true" : "false",
    (double)envPm25,
    (double)envO3,
    (double)envHumidity,
    (double)(fingerDetected ? spo2Est : 0.0f),
    fingerDetected ? "true" : "false",
    mpu6050Ready ? "true" : "false",
    max30102Ready ? "true" : "false"
  );

#if TWINKLE_HAS_ROUTER_BRIDGE
  Bridge.notify("twinkle_packet", String(jsonBuf));
#else
  Serial.println(jsonBuf);
#endif
}

// ---------------------------------------------------------------------------
// Arduino Lifecycle
// ---------------------------------------------------------------------------
void setup() {
  Wire.begin();          // D20 (SDA) / D21 (SCL) at 3.3 V on Arduino UNO Q
  Wire.setClock(100000); // 100 kHz Standard Mode for reliable breadboard jumper wiring
#if DT_NODE_HAS_PROP(DT_PATH(zephyr_user), i2cs) && (DT_PROP_LEN(DT_PATH(zephyr_user), i2cs) > 1)
  Wire1.begin();
  Wire1.setClock(100000);
#endif
#if DT_NODE_HAS_PROP(DT_PATH(zephyr_user), i2cs) && (DT_PROP_LEN(DT_PATH(zephyr_user), i2cs) > 2)
  Wire2.begin();
  Wire2.setClock(100000);
#endif

#if TWINKLE_HAS_RGB
  pinMode(PIN_RGB_R, OUTPUT);
  pinMode(PIN_RGB_G, OUTPUT);
  pinMode(PIN_RGB_B, OUTPUT);
  setRgbColor(false, true, false);
#endif

#if TWINKLE_HAS_LED_MATRIX
  ledMatrix.begin();
  ledMatrix.setGrayscaleBits(1);
  ledMatrix.clear();
#endif

  initFlexSensor();
  initMPU6050();
  initMAX30102();

#if TWINKLE_HAS_ROUTER_BRIDGE
  Bridge.begin();
  Monitor.begin();
  Bridge.provide("set_risk_state", handleRiskStateCommand);
  Monitor.print("Twinkle MCU ready | MPU6050=");
  Monitor.print(mpu6050Ready ? "OK" : "FAIL");
  Monitor.print(" MAX30102=");
  Monitor.println(max30102Ready ? "OK" : "FAIL");
#else
  Serial.begin(115200);
#endif

  uint32_t nowMs = millis();
  nextSampleUs = micros() + SAMPLE_INTERVAL_US;
  lastPacketMs = nowMs;
  lastMatrixMs = nowMs;
  lastRetryMs  = nowMs;
}

void loop() {
#if !TWINKLE_HAS_ROUTER_BRIDGE
  pollCommands();
#endif

  uint32_t nowUs = micros();
  if ((int32_t)(nowUs - nextSampleUs) >= 0) {
    if ((int32_t)(nowUs - nextSampleUs) > 5 * (int32_t)SAMPLE_INTERVAL_US) {
      nextSampleUs = nowUs;
    }
    nextSampleUs += SAMPLE_INTERVAL_US;

    uint32_t nowMs = millis();
    sampleFlexSensor(nowMs);
    sampleMPU6050(nowMs);
    sampleMAX30102(nowMs);
    queueRawBatchSample(nowMs);
  }

  uint32_t nowMs = millis();

  // Periodically retry disconnected I2C sensors every 5 seconds
  if ((!mpu6050Ready || !max30102Ready) && (nowMs - lastRetryMs >= 5000UL)) {
    lastRetryMs = nowMs;
    if (!mpu6050Ready) initMPU6050();
    if (!max30102Ready) initMAX30102();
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
