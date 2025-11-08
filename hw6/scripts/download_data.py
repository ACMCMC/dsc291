"""
Download Fashion MNIST dataset from GitHub repository
"""
import os
import gzip
import urllib.request
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'fashion_mnist')

# Fashion MNIST URLs from official GitHub repository
BASE_URL = 'http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/'
FILES = {
    'train-images-idx3-ubyte.gz': 'train_images.gz',
    'train-labels-idx1-ubyte.gz': 'train_labels.gz',
    't10k-images-idx3-ubyte.gz': 'test_images.gz',
    't10k-labels-idx1-ubyte.gz': 'test_labels.gz'
}

def download_file(url, filepath):
    """Download a file from URL to filepath"""
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, filepath)
    print(f"Saved to {filepath}")

def extract_gz(gz_path, output_path):
    """Extract gzip file"""
    print(f"Extracting {gz_path}...")
    with gzip.open(gz_path, 'rb') as f_in:
        with open(output_path, 'wb') as f_out:
            f_out.write(f_in.read())
    print(f"Extracted to {output_path}")

def load_images(filepath):
    """Load images from idx3-ubyte file"""
    with open(filepath, 'rb') as f:
        data = f.read()
    # Check magic number
    magic = int.from_bytes(data[0:4], 'big')
    assert magic == 2051, f"Invalid magic number for images: {magic}"
    
    n_images = int.from_bytes(data[4:8], 'big')
    n_rows = int.from_bytes(data[8:12], 'big')
    n_cols = int.from_bytes(data[12:16], 'big')
    
    images = np.frombuffer(data[16:], dtype=np.uint8)
    images = images.reshape(n_images, n_rows * n_cols).astype(np.float32) / 255.0
    
    print(f"Loaded {n_images} images of size {n_rows}x{n_cols}")
    return images

def load_labels(filepath):
    """Load labels from idx1-ubyte file"""
    with open(filepath, 'rb') as f:
        data = f.read()
    
    # Check magic number
    magic = int.from_bytes(data[0:4], 'big')
    assert magic == 2049, f"Invalid magic number for labels: {magic}"
    
    n_labels = int.from_bytes(data[4:8], 'big')
    labels = np.frombuffer(data[8:], dtype=np.uint8)
    
    print(f"Loaded {n_labels} labels")
    return labels

def main():
    """Download and prepare Fashion MNIST dataset"""
    print("=" * 60)
    print("Fashion MNIST Download Script")
    print("=" * 60)
    
    # Create data directory
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"\nData directory: {DATA_DIR}")
    
    # Download and extract files
    for remote_name, local_name in FILES.items():
        gz_path = os.path.join(DATA_DIR, local_name)
        extracted_path = gz_path[:-3]  # Remove .gz extension
        
        # Download if not exists
        if not os.path.exists(gz_path):
            url = BASE_URL + remote_name
            download_file(url, gz_path)
        else:
            print(f"{gz_path} already exists, skipping download")
        
        # Extract if not exists
        if not os.path.exists(extracted_path):
            extract_gz(gz_path, extracted_path)
        else:
            print(f"{extracted_path} already exists, skipping extraction")
    
    print("\n" + "=" * 60)
    print("Verifying dataset...")
    print("=" * 60)
    
    # Verify by loading
    train_images = load_images(os.path.join(DATA_DIR, 'train_images'))
    train_labels = load_labels(os.path.join(DATA_DIR, 'train_labels'))
    test_images = load_images(os.path.join(DATA_DIR, 'test_images'))
    test_labels = load_labels(os.path.join(DATA_DIR, 'test_labels'))
    
    print(f"\nTrain images shape: {train_images.shape}")
    print(f"Train labels shape: {train_labels.shape}")
    print(f"Test images shape: {test_images.shape}")
    print(f"Test labels shape: {test_labels.shape}")
    
    print("\n" + "=" * 60)
    print("Dataset downloaded and verified successfully!")
    print("=" * 60)

if __name__ == '__main__':
    main()
