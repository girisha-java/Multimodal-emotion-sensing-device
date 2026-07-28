import threading
import time
import os
import sys
import statistics
import cv2
import numpy as np

# Try importing hardware-specific libraries safely for testing
try:
    import smbus2
    sys.modules['smbus'] = smbus2
    import board
    import busio
    from adafruit_ads1x15.analog_in import AnalogIn
    import adafruit_ads1x15.ads1115 as ADS
    from max30102 import MAX30102
    import hrcalc
    HARDWARE_AVAILABLE = True
except ImportError:
    HARDWARE_AVAILABLE = False

try:
    from picamera2 import Picamera2
    PICAM_AVAILABLE = True
except ImportError:
    PICAM_AVAILABLE = False

import tflite_runtime.interpreter as tflite

# Global telemetry state
latest_biometric_state = "INITIALIZING..."
running_flag = True


def sensor_thread_func():
    global latest_biometric_state, running_flag

    if not HARDWARE_AVAILABLE:
        latest_biometric_state = "DEMO/OFFLINE MODE"
        return

    try:
        i2c = busio.I2C(board.SCL, board.SDA)
        ads = ADS.ADS1115(i2c, gain=1)
        m = MAX30102()

        chan_temp = AnalogIn(ads, 0)
        chan_gsr = AnalogIn(ads, 1)

        def get_filtered_temp(channel):
            samples = []
            for _ in range(15):
                samples.append(channel.voltage * 100)
                time.sleep(0.002)
            samples.sort()
            return sum(samples[5:-5]) / 5.0

        while running_flag:
            temp_readings, gsr_readings = [], []
            ir_full, red_full = [], []

            for _ in range(20):
                if not running_flag:
                    break
                temp_readings.append(get_filtered_temp(chan_temp))
                gsr_readings.append(chan_gsr.value)

                try:
                    red, ir = m.read_sequential()
                    ir_full.extend(ir)
                    red_full.extend(red)
                except Exception:
                    pass
                time.sleep(0.1)

            if not running_flag or not temp_readings:
                break

            avg_temp = statistics.median(temp_readings)
            temp_delta = abs(temp_readings[-1] - temp_readings[0])
            avg_gsr = statistics.median(gsr_readings)
            gsr_start = gsr_readings[0]

            highest_bpm, lowest_bpm = 0, 999
            heart_valid = False

            for start_idx in [0, 100, 200]:
                if len(ir_full) >= (start_idx + 125):
                    try:
                        w_ir = ir_full[start_idx : start_idx + 125]
                        w_red = red_full[start_idx : start_idx + 125]
                        bpm, v_bpm, _, _ = hrcalc.calc_hr_and_spo2(w_ir, w_red)
                        if v_bpm and 45 < bpm < 220:
                            heart_valid = True
                            if bpm > highest_bpm:
                                highest_bpm = bpm
                            if bpm < lowest_bpm:
                                lowest_bpm = bpm
                    except Exception:
                        continue

            s1 = "STRESSED" if (avg_temp < 29.0 or temp_delta > 0.6) else "CALM"
            s2 = "STRESSED" if (avg_gsr > (gsr_start * 1.15)) else "CALM"

            if heart_valid:
                s3 = (
                    "STRESSED"
                    if (highest_bpm > 80 or lowest_bpm < 58)
                    else "CALM"
                )
            else:
                s3 = "NO SIGNAL"

            score = (
                (1 if s1 == "STRESSED" else 0)
                + (1 if s2 == "STRESSED" else 0)
                + (1 if s3 == "STRESSED" else 0)
            )

            final_state = "STRESSED" if score >= 2 else "CALM"
            latest_biometric_state = f"{final_state} ({score}/3)"

    except Exception as e:
        latest_biometric_state = f"Sensor Error: {e}"
    finally:
        try:
            m.shutdown()
        except Exception:
            pass


def main():
    global running_flag, latest_biometric_state

    # Start background telemetry thread
    bio_thread = threading.Thread(target=sensor_thread_func, daemon=True)
    bio_thread.start()

    face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    interpreter = tflite.Interpreter(model_path="emotions.tflite")
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    emotion_labels = [
        "Angry",
        "Disgust",
        "Fear",
        "Happy",
        "Sad",
        "Surprise",
        "Neutral",
    ]

    if PICAM_AVAILABLE:
        picam2 = Picamera2()
        config = picam2.create_preview_configuration(
            main={"size": (640, 480), "format": "RGB888"}
        )
        picam2.configure(config)
        picam2.start()

    prev_time = time.time()
    print("=== EMOSPHERE UNIFIED ENGINE RUNNING ===")

    try:
        while True:
            if PICAM_AVAILABLE:
                frame = picam2.capture_array()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            else:
                # Standalone test placeholder if running on PC without Pi Camera
                frame = np.zeros((480, 640, 3), dtype=np.uint8)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.3, minNeighbors=5
            )

            for x, y, w, h in faces:
                roi = gray[y : y + h, x : x + w]
                roi = cv2.resize(roi, (48, 48))
                roi = roi / 255.0
                roi = np.reshape(roi, (1, 48, 48, 1)).astype(np.float32)

                interpreter.set_tensor(input_details[0]["index"], roi)
                interpreter.invoke()
                prediction = interpreter.get_tensor(output_details[0]["index"])

                facial_emotion = emotion_labels[np.argmax(prediction)]

                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 105, 180), 2)
                cv2.putText(
                    frame,
                    f"Emotion: {facial_emotion}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

            curr_time = time.time()
            fps = (
                1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            )
            prev_time = curr_time

            cv2.rectangle(frame, (0, 0), (640, 40), (30, 30, 30), -1)
            cv2.putText(
                frame,
                f"FPS: {int(fps)} | Biometrics: {latest_biometric_state}",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            cv2.imshow("EmoSphere - Multimodal Fusion", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    finally:
        running_flag = False
        if PICAM_AVAILABLE:
            picam2.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()