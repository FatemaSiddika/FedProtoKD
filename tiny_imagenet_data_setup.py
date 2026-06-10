import urllib.request
import zipfile
import os
import sys
import shutil

# --- Configuration ---
# The directory for storing all data
DATA_ROOT = "./data"
# The official Stanford URL for the dataset
TINY_IMAGENET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"

# Paths derived from the configuration
TINY_IMAGENET_ZIP_PATH = os.path.join(DATA_ROOT, "tiny-imagenet-200.zip")
TINY_IMAGENET_ROOT = os.path.join(DATA_ROOT, "tiny-imagenet-200")

# Validation Fix Paths (used in the second part)
VAL_RAW_PATH = os.path.join(TINY_IMAGENET_ROOT, 'val')
VAL_IMAGES_PATH = os.path.join(VAL_RAW_PATH, 'images')
VAL_ANNOTATIONS_FILE = os.path.join(VAL_RAW_PATH, 'val_annotations.txt')
VAL_RESTRUCTURED_PATH = os.path.join(TINY_IMAGENET_ROOT, 'val')
# ---------------------

def download_and_extract():
    """
    Downloads and extracts the Tiny ImageNet dataset.
    """
    print("---  Starting Download & Extraction ---")
    
    # Create the root data directory if it doesn't exist
    os.makedirs(DATA_ROOT, exist_ok=True)

    try:
        # --- 1. Download the dataset ---
        if os.path.exists(TINY_IMAGENET_ZIP_PATH):
            print(f"Archive already exists at {TINY_IMAGENET_ZIP_PATH}. Skipping download.")
        else:
            print(f"Downloading TinyImageNet dataset from {TINY_IMAGENET_URL}...")
            urllib.request.urlretrieve(TINY_IMAGENET_URL, TINY_IMAGENET_ZIP_PATH)
            print(f"Dataset downloaded to: {TINY_IMAGENET_ZIP_PATH}")
        
        # --- 2. Extract the dataset ---
        if os.path.isdir(TINY_IMAGENET_ROOT):
            print(f"Dataset already extracted at {TINY_IMAGENET_ROOT}. Skipping extraction.")
        else:
            print(f"Extracting {TINY_IMAGENET_ZIP_PATH} to {DATA_ROOT}...")
            with zipfile.ZipFile(TINY_IMAGENET_ZIP_PATH, 'r') as zip_ref:
                zip_ref.extractall(DATA_ROOT)
            print("Extraction complete.")
        
        # --- 3. Verify extraction ---
        train_folder = os.path.join(TINY_IMAGENET_ROOT, "train")
        if os.path.isdir(train_folder):
            print(f"\nSuccess! Found extracted train folder at: {train_folder}")
        else:
            print(f"\nError: Expected folder '{train_folder}' not found after extraction.")
            print("Please check the zip file contents and permissions.")
            sys.exit(1) # Exit with an error
            
    except Exception as e:
        print(f"\nAn error occurred during download/extraction:")
        print(f"\nError details: {e}")
        print("Please check your internet connection or file permissions.")
        sys.exit(1)

    print("--- Download & Extraction Complete ---\n")

def fix_tiny_imagenet_val_structure():
    """
    Restructures the Tiny ImageNet validation set.
    It moves images from the flat 'val/images' folder into class subdirectories 
    in 'val_restructured/', using the mappings in 'val_annotations.txt'.
    This is required for compatibility with PyTorch's ImageFolder.
    """
    print("--- 🛠️ Starting Validation Structure Fix ---")
    
    # --- Check for prerequisites ---
    if not os.path.isdir(VAL_IMAGES_PATH):
        print(f"Error: Raw validation images directory not found at {VAL_IMAGES_PATH}")
        print("Run the download_and_extract function first.")
        return
    
    if not os.path.isfile(VAL_ANNOTATIONS_FILE):
        print(f"Error: Annotation file not found at {VAL_ANNOTATIONS_FILE}")
        return

    # --- Check if already done ---
    # Check if the restructured directory exists and contains class folders
    if os.path.isdir(VAL_RESTRUCTURED_PATH) and len(os.listdir(VAL_RESTRUCTURED_PATH)) == 200:
        print(f"Validation data already appears to be restructured at {VAL_RESTRUCTURED_PATH}")
        return

    # --- Perform restructuring ---
    print(f"Restructuring validation data for ImageFolder compatibility...")
    os.makedirs(VAL_RESTRUCTURED_PATH, exist_ok=True)

    try:
        # Read the annotation file
        with open(VAL_ANNOTATIONS_FILE, 'r') as f:
            for line in f:
                # Format: image_name \t class_synset \t x \t y \t h \t w
                parts = line.strip().split('\t')
                if len(parts) < 2:
                    continue 

                image_name = parts[0]
                class_synset = parts[1] # e.g., 'n01443537'
                
                src_image_path = os.path.join(VAL_IMAGES_PATH, image_name)
                dest_class_dir = os.path.join(VAL_RESTRUCTURED_PATH, class_synset)
                
                # 1. Create the class folder
                os.makedirs(dest_class_dir, exist_ok=True)
                
                # 2. Define the final destination path
                dest_image_path = os.path.join(dest_class_dir, image_name)
                
                # 3. Move the file
                if os.path.exists(src_image_path):
                    # We use shutil.move which is an atomic operation if possible, 
                    # and cleans up the source file (i.e., removes it from VAL_IMAGES_PATH)
                    shutil.move(src_image_path, dest_image_path)
                # else: File was already moved in a previous, incomplete run, or error
                # print(f"Warning: Image {image_name} not found in raw folder. Skipping.")


        # OPTIONAL: Remove the now-empty 'val/images' folder for cleanliness
        # This can be risky if the script fails midway, but is good practice if successful.
        if not os.listdir(VAL_IMAGES_PATH):
             shutil.rmtree(VAL_RAW_PATH) # Removes the val folder (now empty)
             print(f"Cleaned up raw validation folder: {VAL_RAW_PATH}")


        print("\n Restructuring complete!")
        print(f"Validation data is now structured in: {VAL_RESTRUCTURED_PATH}")

    except Exception as e:
        print(f"\n An error occurred during restructuring: {e}")
        print("Please check file permissions and paths.")
        sys.exit(1) # Exit with an error

    print("---  Validation Structure Fix Complete ---\n")

if __name__ == "__main__":
    download_and_extract()
    fix_tiny_imagenet_val_structure()
    
    print("--- All Setup Steps Complete ---")
    print(f"Dataset root is: {TINY_IMAGENET_ROOT}")
    print(f"Training data is in: {os.path.join(TINY_IMAGENET_ROOT, 'train')}")
    print(f"Validation data is in: {VAL_RESTRUCTURED_PATH}")
    print("You can now run your main training script.")
    print(f"You can optionally remove the archive file to save space: rm {TINY_IMAGENET_ZIP_PATH}")