import sys
import os
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vision.disease_detector import CropDiseaseDetector, DEFAULT_MODEL_PATH

def test_detector():
    print("---------------------------------------------")
    print("Testing CropDiseaseDetector integration...")
    print(f"Default model path: {DEFAULT_MODEL_PATH}")
    print(f"Model exists? {os.path.exists(DEFAULT_MODEL_PATH)}")
    
    # 1. Initialize detector with default path
    print("Initializing detector...")
    detector = CropDiseaseDetector()
    
    # Check if model loaded successfully
    if detector.deep_model is not None:
        print("Success: Deep model is loaded!")
    else:
        print("Failure: Deep model could not be loaded!")
        sys.exit(1)
        
    # 2. Create a dummy green image representing a leaf
    print("Creating dummy leaf image...")
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Fill with green to segment leaf
    dummy_img[:, :] = [40, 150, 40]
    
    # Save dummy image
    test_img_path = "temp_test_leaf.jpg"
    cv2.imwrite(test_img_path, dummy_img)
    
    # 3. Scan the image
    print("Running scan_from_file on dummy leaf image...")
    try:
        result = detector.scan_from_file(test_img_path)
        print("Scan completed successfully!")
        print(f"Overall Severity: {result.overall_severity}")
        print(f"Total Affected %: {result.total_affected_percent}")
        print(f"Number of diseases detected: {len(result.diseases)}")
        print(f"Recommendations: {result.recommendations}")
        if len(result.diseases) > 0:
            print(f"First disease name: {result.diseases[0].name}")
            print(f"First disease confidence: {result.diseases[0].confidence}")
            print(f"First disease affected %: {result.diseases[0].affected_area_percent}")
            print(f"Number of bounding boxes: {len(result.diseases[0].bounding_boxes)}")
    except Exception as e:
        print(f"Scan failed: {e}")
        if os.path.exists(test_img_path):
            os.remove(test_img_path)
        sys.exit(1)
        
    # Clean up
    if os.path.exists(test_img_path):
        os.remove(test_img_path)
        
    # 4. Test fallback logic by using an invalid path
    print("---------------------------------------------")
    print("Testing fallback logic with invalid model path...")
    fallback_detector = CropDiseaseDetector(model_path="non_existent_file.onnx")
    assert fallback_detector.deep_model is None, "Deep model should be None for invalid path!"
    print("Fallback detector initialized successfully with deep_model=None.")
    
    print("All tests passed successfully! [Seedling]")
    print("---------------------------------------------")

if __name__ == "__main__":
    test_detector()
