#!/usr/bin/env python3
# Line Following Robot with Surface Calibration and Adaptive Processing

import RPi.GPIO as GPIO
import time
import cv2
import numpy as np
from picamera2 import Picamera2

# Motor Control Setup
GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)

# GPIO setup for L298N
IN1 = 17  # Motor A (left) forward
IN2 = 27  # Motor A (left) reverse
ENA = 18  # Motor A PWM
IN3 = 22  # Motor B (right) forward
IN4 = 23  # Motor B (right) reverse
ENB = 24  # Motor B PWM

GPIO.setup(IN1, GPIO.OUT)
GPIO.setup(IN2, GPIO.OUT)
GPIO.setup(ENA, GPIO.OUT)
GPIO.setup(IN3, GPIO.OUT)
GPIO.setup(IN4, GPIO.OUT)
GPIO.setup(ENB, GPIO.OUT)

# Initialize PWM
pwm_left = GPIO.PWM(ENA, 1000)
pwm_right = GPIO.PWM(ENB, 1000)
pwm_left.start(0)
pwm_right.start(0)

def set_motors(left_speed, right_speed):
    left_speed_abs = max(0, min(100, abs(left_speed)))
    right_speed_abs = max(0, min(100, abs(right_speed)))
    
    # Left motor
    if left_speed > 0:
        GPIO.output(IN1, GPIO.LOW)
        GPIO.output(IN2, GPIO.HIGH)
        pwm_left.ChangeDutyCycle(left_speed_abs)
    elif left_speed < 0:
        GPIO.output(IN1, GPIO.HIGH)
        GPIO.output(IN2, GPIO.LOW)
        pwm_left.ChangeDutyCycle(left_speed_abs)
    else:
        GPIO.output(IN1, GPIO.LOW)
        GPIO.output(IN2, GPIO.LOW)
        pwm_left.ChangeDutyCycle(0)
    
    # Right motor
    if right_speed > 0:
        GPIO.output(IN3, GPIO.LOW)
        GPIO.output(IN4, GPIO.HIGH)
        pwm_right.ChangeDutyCycle(right_speed_abs)
    elif right_speed < 0:
        GPIO.output(IN3, GPIO.HIGH)
        GPIO.output(IN4, GPIO.LOW)
        pwm_right.ChangeDutyCycle(right_speed_abs)
    else:
        GPIO.output(IN3, GPIO.LOW)
        GPIO.output(IN4, GPIO.LOW)
        pwm_right.ChangeDutyCycle(0)

def stop_motors():
    set_motors(0, 0)

# Camera Setup
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (320, 240)})
picam2.configure(config)
picam2.start()

# PID Parameters
KP = 1.0
KD = 0.0
KI = 0.0
BASE_SPEED = 30
last_error = 0
integral = 0
running = False
lost_line_frames = 0

# Calibration parameters
CALIBRATION_SAMPLES = 30  # Number of frames for calibration
calibration_complete = False
background_intensity = None
line_intensity = None
intensity_threshold = None
calibration_data = []

def calibrate_surface():
    global calibration_complete, background_intensity, line_intensity, intensity_threshold
    
    print("Starting surface calibration...")
    print("Place robot on background surface (no line) for 2 seconds")
    time.sleep(2)
    
    # Capture background samples
    bg_samples = []
    for _ in range(CALIBRATION_SAMPLES):
        frame = picam2.capture_array()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bg_samples.append(gray)
        time.sleep(0.05)
    
    print("Place robot on line surface for 2 seconds")
    time.sleep(2)
    
    # Capture line samples
    line_samples = []
    for _ in range(CALIBRATION_SAMPLES):
        frame = picam2.capture_array()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        line_samples.append(gray)
        time.sleep(0.05)
    
    # Calculate average intensities
    background_intensity = np.mean(bg_samples)
    line_intensity = np.mean(line_samples)
    
    # Set threshold midway between background and line
    intensity_threshold = (background_intensity + line_intensity) / 2
    calibration_complete = True
    
    print(f"Calibration complete!")
    print(f"Background: {background_intensity:.1f}, Line: {line_intensity:.1f}, Threshold: {intensity_threshold:.1f}")

def process_frame(image):
    global last_error, integral, lost_line_frames, intensity_threshold
    
    if not calibration_complete:
        return image, image, False
    
    height, width = image.shape[:2]
    roi_top = int(height * 0.4)
    roi_bottom = int(height * 0.8)
    roi = image[roi_top:roi_bottom, :]
    
    # Convert to grayscale and apply blur
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply calibration-based threshold
    _, thresh = cv2.threshold(blur, intensity_threshold, 255, cv2.THRESH_BINARY_INV)
    
    # Apply morphological operations to clean image
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)  # Remove noise
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)  # Fill gaps
    
    # Create visualizations
    main_visual = image.copy()
    processed_visual = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    
    # Draw ROI boundaries
    cv2.rectangle(main_visual, (0, roi_top), (width-1, roi_bottom), (0, 255, 255), 1)
    
    if running:
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                # Draw on both images
                cv2.circle(main_visual, (cx, cy + roi_top), 5, (0, 0, 255), -1)
                cv2.circle(processed_visual, (cx, cy), 5, (0, 0, 255), -1)
                
                # Calculate error relative to ROI center
                roi_center = roi.shape[1] // 2
                error = cx - roi_center
                integral += error
                derivative = error - last_error
                last_error = error
                adjust = KP * error + KI * integral + KD * derivative
                left = max(0, min(100, BASE_SPEED + adjust))
                right = max(0, min(100, BASE_SPEED - adjust))
                
                set_motors(left, right)
                lost_line_frames = 0
                
                # Debug info
                cv2.putText(main_visual, f"RUNNING | BASE: {BASE_SPEED}", 
                            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(main_visual, f"Error: {int(error)}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(main_visual, f"Left: {int(left)} | Right: {int(right)}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(main_visual, f"Threshold: {intensity_threshold:.1f}", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                return main_visual, processed_visual, True
        
        # Line lost: search behavior
        lost_line_frames += 1
        
        # Calculate search parameters
        SEARCH_BASE = 20
        SEARCH_GAIN = 0.5
        adjust = SEARCH_GAIN * last_error
        left_speed = SEARCH_BASE + adjust
        right_speed = SEARCH_BASE - adjust
        
        # Clamp motor speeds
        left_speed = max(0, min(100, left_speed))
        right_speed = max(0, min(100, right_speed))
        
        set_motors(left_speed, right_speed)
        
        # Display search status
        cv2.putText(main_visual, "SEARCHING - Line lost", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(main_visual, f"Last Error: {int(last_error)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return main_visual, processed_visual, False
    else:
        # Show paused status
        if calibration_complete:
            status = f"PAUSED | BG: {background_intensity:.1f} LINE: {line_intensity:.1f}"
        else:
            status = "PAUSED - Calibration needed!"
        cv2.putText(main_visual, status, (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        stop_motors()
        return main_visual, processed_visual, False

def handle_key_input(key):
    global KP, KI, KD, BASE_SPEED, integral, running, lost_line_frames
    
    step = 0.1
    speed_step = 1
    
    if key == ord('q'):
        return False
    elif key == ord('p'):
        KP += step
    elif key == ord('P'):
        KP = max(0, KP - step)
    elif key == ord('i'):
        KI += step
    elif key == ord('I'):
        KI = max(0, KI - step)
    elif key == ord('d'):
        KD += step
    elif key == ord('D'):
        KD = max(0, KD - step)
    elif key == ord('s'):
        BASE_SPEED = min(100, BASE_SPEED + speed_step)
    elif key == ord('S'):
        BASE_SPEED = max(0, BASE_SPEED - speed_step)
    elif key == ord('r'):
        integral = 0
    elif key == ord(' '):
        running = not running
        lost_line_frames = 0
        if running:
            print("Robot started")
        else:
            print("Robot paused")
            stop_motors()
    elif key == ord('c'):
        calibrate_surface()
    
    print(f"Parameters: KP={KP:.2f} KI={KI:.2f} KD={KD:.2f} BASE={BASE_SPEED}")
    return True

try:
    print("Robot initialized. Press SPACE to start/stop, Q to quit")
    print("Press 'C' to calibrate surface")
    
    while True:
        frame = picam2.capture_array()
        main_view, processed_view, found = process_frame(frame)
        
        # Show calibration status if not complete
        if not calibration_complete:
            cv2.putText(main_view, "CALIBRATION NEEDED! Press 'C'", 
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        cv2.imshow("Line Follower - Main View", main_view)
        cv2.imshow("Line Follower - Processed View", processed_view)
        
        key = cv2.waitKey(1) & 0xFF
        if not handle_key_input(key):
            break

except KeyboardInterrupt:
    print("Stopping...")

finally:
    stop_motors()
    pwm_left.stop()
    pwm_right.stop()
    GPIO.cleanup()
    cv2.destroyAllWindows()
    picam2.stop()