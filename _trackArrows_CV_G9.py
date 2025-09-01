import cv2
import numpy as np
import time
import os

# Preprocess template to detect white arrows on black background
def preprocess_template(template):
    # Invert colors: white becomes black, black becomes white
    inverted = cv2.bitwise_not(template)
    
    # Threshold to get binary image
    _, binary = cv2.threshold(inverted, 127, 255, cv2.THRESH_BINARY)
    
    # Find contours and get the arrow shape only
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # Get the largest contour (the arrow)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Create mask of the arrow
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, [largest_contour], -1, 255, -1)
        
        # Apply mask to get only the arrow
        result = cv2.bitwise_and(binary, binary, mask=mask)
        return result
    
    return inverted

# Preprocess the input frame
def preprocess_frame(frame):
    resized = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Use adaptive threshold to detect white arrows
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                  cv2.THRESH_BINARY_INV, 11, 2)
    
    # Morphological operations to clean up the image
    kernel = np.ones((3,3), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    
    return resized, gray, cleaned

# Find arrow contours in the frame
def find_arrow_contours(edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    arrow_contours = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if 100 < area < 5000:  # Filter by size
            # Check if it has arrow-like shape
            approx = cv2.approxPolyDP(contour, 0.03 * cv2.arcLength(contour, True), True)
            if 5 <= len(approx) <= 8:  # Arrows typically have 5-7 points
                arrow_contours.append((contour, approx))
    
    return arrow_contours

# Determine arrow direction based on shape
def determine_arrow_direction(contour, approx):
    # Get bounding rectangle
    x, y, w, h = cv2.boundingRect(contour)
    
    # Get moments to find center
    M = cv2.moments(contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = x + w//2, y + h//2
    
    # Analyze the shape to determine direction
    hull = cv2.convexHull(approx, returnPoints=False)
    
    if len(hull) >= 3:
        # Find the tip of the arrow (point farthest from center)
        max_dist = 0
        tip_idx = 0
        for i, point in enumerate(approx):
            dist = np.sqrt((point[0][0] - cx)**2 + (point[0][1] - cy)**2)
            if dist > max_dist:
                max_dist = dist
                tip_idx = i
        
        tip = approx[tip_idx][0]
        
        # Determine direction based on tip position relative to center
        if tip[0] < cx - w//4:  # Tip is on left side
            return "Left Arrow"
        elif tip[0] > cx + w//4:  # Tip is on right side
            return "Right Arrow"
        else:  # Tip is centered
            return "Forward Arrow"
    
    return "Unknown"

# Perform template matching with preprocessed templates
def template_match(roi, templates):
    if roi is None or len(roi) == 0:
        return None
        
    labels = ['Left Arrow', 'Right Arrow', 'Forward Arrow']
    match_results = []
    
    # Preprocess ROI
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    _, roi_binary = cv2.threshold(roi_gray, 127, 255, cv2.THRESH_BINARY_INV)
    
    for t, label in zip(templates, labels):
        if t is None:
            continue
            
        try:
            resized_roi = cv2.resize(roi_binary, (t.shape[1], t.shape[0]))
            result = cv2.matchTemplate(resized_roi, t, cv2.TM_CCOEFF_NORMED)
            match_results.append((result.max(), label))
        except Exception as e:
            continue
            
    return max(match_results, key=lambda x: x[0]) if match_results else None

def trackArrows_CV(frame, templates, fps, stats):
    resized, gray, edges = preprocess_frame(frame)
    arrow_contours = find_arrow_contours(edges)
    detected_arrow = False
    
    for contour, approx in arrow_contours:
        try:
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Determine direction using shape analysis
            direction = determine_arrow_direction(contour, approx)
            
            # Optional: Use template matching for verification
            if templates:
                roi = resized[y:y+h, x:x+w]
                template_match_result = template_match(roi, templates)
                if template_match_result and template_match_result[0] > 0.6:
                    direction = template_match_result[1]
            
            # Draw results
            cv2.drawContours(resized, [contour], -1, (0, 255, 0), 2)
            cv2.putText(resized, direction, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            detected_arrow = True
            stats['detected_frames'] += 1
            
        except Exception as e:
            continue
    
    if detected_arrow:
        stats['total_frames'] += 1
    
    cv2.putText(resized, f'FPS: {fps:.2f}', (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    
    return resized

if __name__ == '__main__':
    # Template paths
    template_paths = ['left_arrow.jpg', 'right_arrow.JPG', 'forward_arrow.jpg']
    
    templates = []
    for path in template_paths:
        if os.path.exists(path):
            template = cv2.imread(path, 0)
            if template is not None:
                # Preprocess template to extract the arrow shape
                processed_template = preprocess_template(template)
                templates.append(processed_template)
                print(f"Successfully loaded and processed: {path}")
                
                # Display template for debugging
                cv2.imshow(f'Template: {path}', processed_template)
                cv2.waitKey(100)  # Brief display
            else:
                print(f"Could not load: {path}")
        else:
            print(f"File not found: {path}")
    
    print(f"Loaded {len(templates)} templates")
    
    cap = cv2.VideoCapture(0)
    stats = {'total_frames': 0, 'detected_frames': 0}
    prev_time = time.time()
    
    # Close template windows
    cv2.destroyAllWindows()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: 
            break
        
        fps = 1 / (time.time() - prev_time)
        prev_time = time.time()
        
        processed_frame = trackArrows_CV(frame, templates, fps, stats)
        cv2.imshow('Arrow Detection - White Arrows', processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    accuracy = stats['detected_frames'] / stats['total_frames'] * 100 if stats['total_frames'] > 0 else 0
    print(f'Processed {stats["total_frames"]} frames with arrows detected in {stats["detected_frames"]} frames')
    print(f'Detection accuracy: {accuracy:.2f}%')