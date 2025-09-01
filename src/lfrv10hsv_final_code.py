#!/usr/bin/env python3
# Line Following Robot with HSV Thresholding and Line Recovery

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
config = picam2.create_preview_configuration(main={"size": (350, 100)})
picam2.configure(config)
picam2.start()

# PID Parameters
KP = 1
KD = 6.0
KI = 0.0
BASE_SPEED = 30
max_speed = 40
last_error = 0
integral = 0
running = False
lost_line_frames = 0

# Line recovery parameters
MAX_LOST_FRAMES = 10  # Max frames to try recovery before stopping
RECOVERY_BASE_SPEED = 20  # Base speed during recovery
last_cx = None  # Last known line position

# HSV Thresholding Parameters
# Default values for a black line
LOWER_H = 0
LOWER_S = 0
LOWER_V = 0
UPPER_H = 180
UPPER_S = 255
UPPER_V = 80  # Most important for dark line detection

def hsv_thresholding(roi):
    # Convert to HSV color space
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # Apply blur to reduce noise
    blur = cv2.GaussianBlur(hsv, (5, 5), 0)
    
    # Define HSV range for the line
    lower_bound = np.array([LOWER_H, LOWER_S, LOWER_V])
    upper_bound = np.array([UPPER_H, UPPER_S, UPPER_V])
    
    # Create mask
    mask = cv2.inRange(blur, lower_bound, upper_bound)
    return mask

def process_frame(image):
    global last_error, integral, lost_line_frames, last_cx
    
    height, width = image.shape[:2]
    roi_top = int(height * 0.4)
    roi_bottom = int(height * 0.8)
    roi = image[roi_top:roi_bottom, :]
    
    # Apply HSV thresholding
    thresh = hsv_thresholding(roi)
    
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
        
        line_found = False
        if contours:
            largest = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                last_cx = cx  # Remember last known position
                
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
                left = max(0, min(max_speed, BASE_SPEED + adjust))
                right = max(0, min(max_speed, BASE_SPEED - adjust))
                
                set_motors(left, right)
                lost_line_frames = 0
                line_found = True
                
                # Debug info
                cv2.putText(main_visual, f"RUNNING | BASE: {BASE_SPEED}", 
                            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(main_visual, f"Error: {int(error)}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(main_visual, f"Left: {int(left)} | Right: {int(right)}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(main_visual, f"V Threshold: {UPPER_V}", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # If line not found, try to recover using last known position
        if not line_found:
            lost_line_frames += 1
            
            if last_cx is not None and lost_line_frames < MAX_LOST_FRAMES:
                # Calculate recovery error based on last known position
                roi_center = roi.shape[1] // 2
                error = last_cx - roi_center
                
                # Use proportional control only for recovery
                adjust = KP * error * 1.5  # More aggressive steering during recovery
                left = max(0, min(max_speed, RECOVERY_BASE_SPEED + adjust))
                right = max(0, min(max_speed, RECOVERY_BASE_SPEED - adjust))
                
                set_motors(left, right)
                
                # Display recovery status
                cv2.putText(main_visual, "RECOVERING: Using last position", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(main_visual, f"Last CX: {last_cx}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(main_visual, f"Frames lost: {lost_line_frames}/{MAX_LOST_FRAMES}", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            else:
                # Stop if line lost for too long or no last position
                stop_motors()
                cv2.putText(main_visual, "STOPPED - Line lost", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        return main_visual, processed_visual, line_found
    else:
        # Show paused status
        status = f"PAUSED | V Threshold: {UPPER_V}"
        cv2.putText(main_visual, status, (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        stop_motors()
        return main_visual, processed_visual, False

def handle_key_input(key):
    global KP, KI, KD, BASE_SPEED, integral, running, lost_line_frames
    global UPPER_V, UPPER_S, LOWER_V, LOWER_S  # HSV parameters

    step = 0.1
    speed_step = 1
    v_step = 5
    s_step = 10
    
    if key == ord('q'):
        return False
    elif key == ord('p'):
        KP += step
    elif key == ord('o'):
        KP = max(0, KP - step)
    elif key == ord('i'):
        KI += step
    elif key == ord('I'):
        KI = max(0, KI - step)
    elif key == ord('d'):
        KD += step
    elif key == ord('s'):
        KD = max(0, KD - step)
    elif key == ord('f'):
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
            last_error = 0  # Reset error
        else:
            print("Robot paused")
            stop_motors()
    
    # HSV Threshold Adjustments
    elif key == ord('t'):  # Increase V threshold
        UPPER_V = min(255, UPPER_V + v_step)
        print(f"Upper V increased to: {UPPER_V}")
    elif key == ord('y'):  # Decrease V threshold
        UPPER_V = max(0, UPPER_V - v_step)
        print(f"Upper V decreased to: {UPPER_V}")
    elif key == ord('u'):  # Increase S threshold
        UPPER_S = min(255, UPPER_S + s_step)
        print(f"Upper S increased to: {UPPER_S}")
    elif key == ord('j'):  # Decrease S threshold
        UPPER_S = max(0, UPPER_S - s_step)
        print(f"Upper S decreased to: {UPPER_S}")
    elif key == ord('n'):  # Increase lower S threshold
        LOWER_S = min(255, LOWER_S + s_step)
        print(f"Lower S increased to: {LOWER_S}")
    elif key == ord('b'):  # Decrease lower S threshold
        LOWER_S = max(0, LOWER_S - s_step)
        print(f"Lower S decreased to: {LOWER_S}")
    
    print(f"Parameters: KP={KP:.2f} KI={KI:.2f} KD={KD:.2f} BASE={BASE_SPEED}")
    print(f"HSV: V={UPPER_V}, S={LOWER_S}-{UPPER_S}")
    return True

try:
    print("Robot initialized. Press SPACE to start/stop, Q to quit")
    print("Threshold controls:")
    print("  't' = +V threshold, 'y' = -V threshold")
    print("  'u' = +S threshold, 'j' = -S threshold")
    print("  'n' = +Lower S, 'b' = -Lower S")
    print(f"Recovery: Will use last known position for {MAX_LOST_FRAMES} frames when line is lost")
    
    while True:
        frame = picam2.capture_array()
        main_view, processed_view, found = process_frame(frame)
        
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