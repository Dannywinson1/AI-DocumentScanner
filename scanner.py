import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'  # Change this to your path
import cv2  # OpenCV
import numpy as np
from PIL import Image
import img2pdf
import os
import sys
import argparse  # For better argument handling
import math  # For deskew angle calc
import easyocr

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'])

def extract_text_from_image(img):
    """Extract text from an image using EasyOCR."""
    text = ' '.join(reader.readtext(img, detail=0))
    return text.strip()

def deskew_image(image):
    """Deskew the image to correct the angle."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    print(f"Deskewed image by {angle:.2f} degrees")
    return rotated

def detect_document(image_path):
    """Detect the document in the image."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}. Check the file path and format.")
    
    print(f"Loaded image shape: {img.shape} (height, width, channels)")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 10, 100)  # More sensitive
    kernel = np.ones((3,3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    
    cv2.imwrite("edges_debug.jpg", edges)  # Debug
    print("Saved edges_debug.jpg for inspection.")
    
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:20]  # More candidates
    
    doc_contour = None
    for contour in contours:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.05 * peri, True)  # Looser
        if len(approx) == 4:
            doc_contour = approx
            break
    
    if doc_contour is None:
        print("No contour found - falling back to full image.")
        doc_contour = np.array([[0,0], [img.shape[1]-1,0], [img.shape[1]-1, img.shape[0]-1], [0, img.shape[0]-1]], dtype=np.int32)
    
    return img, doc_contour

def correct_perspective(img, contour):
    """Correct the perspective of the detected document."""
    pts = contour.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")
    
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    
    max_width = max(int(widthA), int(widthB))
    max_height = max(int(heightA), int(heightB))
    
    scale_factor = max(1, min(3, 300 / 72))  # Up to 3x
    if min(max_width, max_height) < 1000:  # Arbitrary threshold for small images
        scale_factor = max(scale_factor, 2)
    max_width = int(max_width * scale_factor)
    max_height = int(max_height * scale_factor)
    print(f"Upscaling image by {scale_factor:.1f}x for better OCR")
    
    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")
    
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(img, M, (max_width, max_height))
    
    return warped

def enhance_image(img, use_threshold=True, sharpen=False, handwriting=False):
    """Enhance the image for better OCR results."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, 20 if handwriting else 10, 7, 21)
    
    if sharpen:
        kernel = np.array([[-1, -1, -1], [-1, 9 + (4 if handwriting else 0), -1], [-1, -1, -1]])
        gray = cv2.filter2D(gray, -1, kernel)
        print("Applied sharpening filter")
    
    if use_threshold:
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)  # Softer for handwriting
        return thresh
    else:
        clahe = cv2.createCLAHE(clipLimit=3.0 if handwriting else 2.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(gray)
        return enhanced_gray

def extract_text(img):
    """Extract text from the image using Tesseract."""
    pil_img = Image.fromarray(img)
    text = pytesseract.image_to_string(pil_img, lang='eng', config='--oem 3 --psm 1')
    return text.strip()

def generate_pdf(img, output_path):
    """Generate a PDF from the enhanced image."""
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    pil_img = Image.fromarray(img)
    pil_img.save("scanned.jpg", "JPEG")  # Temp save as JPG
    with open(output_path, "wb") as f:
        f.write(img2pdf.convert("scanned.jpg"))
    os.remove("scanned.jpg")  # Clean up

def main(input_image_path, output_pdf_path="scanned.pdf", show_images=False, use_threshold=True, sharpen=False, handwriting=False):
    """Main function to process the document scanning."""
    try:
        original_img = cv2.imread(input_image_path)
        if original_img is None:
            raise ValueError(f"Could not load image from {input_image_path}. Check the file path and format.")
        
        print(f"Loaded image shape: {original_img.shape} (height, width, channels)")
        
        # Deskew the image
        original_img = deskew_image(original_img)
        
        enhanced = enhance_image(original_img, use_threshold=use_threshold, sharpen=sharpen, handwriting=handwriting)
        
        # Save for debug
        cv2.imwrite("enhanced.jpg", enhanced)
        print("Saved enhanced.jpg for debugging - check if text is visible here.")
        
        text = extract_text(enhanced)
        if len(text) < 20 or len(text.split()) < 5:  # Garbled/short? Retries
            print("Initial text short/garbled. Trying fallback...")
            fallback_enhanced = enhance_image(original_img, use_threshold=False, sharpen=True, handwriting=True)
            text = extract_text(fallback_enhanced)
            if len(text) < 20:  # Final try on raw image
                raw_gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
                text = extract_text(raw_gray)
        
        print("Extracted Text:\n", text if text else "(Empty - improve photo or use API)")
        
        generate_pdf(enhanced, output_pdf_path)
        print(f"PDF saved to {output_pdf_path}")
        
        if show_images:
            cv2.imshow("Original", cv2.resize(original_img, (800, 600)) if original_img.shape[0] > 600 else original_img)
            cv2.imshow("Enhanced", cv2.resize(enhanced, (800, 600)) if enhanced.shape[0] > 600 else enhanced)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    except ValueError as ve:
        print(f"Error: {ve}")
    except Exception as e:
        print(f"Unexpected error: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Document Scanner using OpenCV and Tesseract")
    parser.add_argument("input_image", nargs="?", help="Path to the input image")
    parser.add_argument("-o", "--output", default="scanned.pdf", help="Path to the output PDF (default: scanned.pdf)")
    parser.add_argument("-s", "--show", action="store_true", help="Show processed images in windows")
    parser.add_argument("--no-threshold", action="store_true", help="Skip binary thresholding for OCR (use enhanced grayscale instead)")
    parser.add_argument("--sharpen", action="store_true", help="Apply sharpening filter to combat blur")
    parser.add_argument("--handwriting", action="store_true", help="Optimize for handwritten text (implies sharpening)")
    
    args = parser.parse_args()
    
    if not args.input_image:
        input_image_path = input("Enter the path to the input image: ").strip()
        if not input_image_path:
            print("No input provided. Exiting.")
            sys.exit(1)
    else:
        input_image_path = args.input_image
    
    use_threshold = not args.no_threshold
    sharpen = args.sharpen or args.handwriting
    main(input_image_path, args.output, args.show, use_threshold, sharpen, args.handwriting)