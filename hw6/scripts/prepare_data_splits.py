"""
Split Fashion MNIST into Parts A, B1, B2, C for membership inference attack
- Part A: 30,000 samples (first half of training set) - for target model
- Part B: 30,000 samples (second half of training set) - split into B1 and B2
  - B1: 15,000 samples - for shadow model training
  - B2: 15,000 samples - for shadow model testing (non-members)
- Part C: 10,000 samples (test set) - for evaluating target model (non-members)
"""
import os
import numpy as np
import pickle

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'fashion_mnist')

def load_images(filepath):
    """Load images from idx3-ubyte file"""
    with open(filepath, 'rb') as f:
        data = f.read()
    magic = int.from_bytes(data[0:4], 'big')
    assert magic == 2051
    n_images = int.from_bytes(data[4:8], 'big')
    n_rows = int.from_bytes(data[8:12], 'big')
    n_cols = int.from_bytes(data[12:16], 'big')
    images = np.frombuffer(data[16:], dtype=np.uint8)
    images = images.reshape(n_images, n_rows * n_cols).astype(np.float32) / 255.0
    return images

def load_labels(filepath):
    """Load labels from idx1-ubyte file"""
    with open(filepath, 'rb') as f:
        data = f.read()
    magic = int.from_bytes(data[0:4], 'big')
    assert magic == 2049
    n_labels = int.from_bytes(data[4:8], 'big')
    labels = np.frombuffer(data[8:], dtype=np.uint8)
    return labels

def create_one_hot(labels, num_classes=10):
    """Convert integer labels to one-hot encoding"""
    return np.eye(num_classes, dtype=np.float32)[labels]

def main():
    """Split dataset into parts A, B1, B2, C"""
    print("=" * 60)
    print("Fashion MNIST Data Splitting")
    print("=" * 60)
    
    # Load full dataset
    print("\nLoading Fashion MNIST...")
    train_images = load_images(os.path.join(DATA_DIR, 'train_images'))
    train_labels_int = load_labels(os.path.join(DATA_DIR, 'train_labels'))
    test_images = load_images(os.path.join(DATA_DIR, 'test_images'))
    test_labels_int = load_labels(os.path.join(DATA_DIR, 'test_labels'))
    
    print(f"Train images: {train_images.shape}")
    print(f"Train labels: {train_labels_int.shape}")
    print(f"Test images: {test_images.shape}")
    print(f"Test labels: {test_labels_int.shape}")
    
    # Convert labels to one-hot
    train_labels = create_one_hot(train_labels_int)
    test_labels = create_one_hot(test_labels_int)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Shuffle training data
    n_train = train_images.shape[0]
    indices = np.random.permutation(n_train)
    train_images_shuffled = train_images[indices]
    train_labels_shuffled = train_labels[indices]
    train_labels_int_shuffled = train_labels_int[indices]
    
    # Split into Part A and Part B (each 30,000 samples)
    split_point = n_train // 2
    
    part_a_images = train_images_shuffled[:split_point]
    part_a_labels = train_labels_shuffled[:split_point]
    part_a_labels_int = train_labels_int_shuffled[:split_point]
    
    part_b_images = train_images_shuffled[split_point:]
    part_b_labels = train_labels_shuffled[split_point:]
    part_b_labels_int = train_labels_int_shuffled[split_point:]
    
    # Split Part B into B1 and B2 (each 15,000 samples)
    b_split_point = part_b_images.shape[0] // 2
    
    part_b1_images = part_b_images[:b_split_point]
    part_b1_labels = part_b_labels[:b_split_point]
    part_b1_labels_int = part_b_labels_int[:b_split_point]
    
    part_b2_images = part_b_images[b_split_point:]
    part_b2_labels = part_b_labels[b_split_point:]
    part_b2_labels_int = part_b_labels_int[b_split_point:]
    
    # Part C is the test set (10,000 samples)
    part_c_images = test_images
    part_c_labels = test_labels
    part_c_labels_int = test_labels_int
    
    print("\n" + "=" * 60)
    print("Data Split Summary")
    print("=" * 60)
    print(f"Part A (Target model training):   {part_a_images.shape[0]:,} samples")
    print(f"Part B1 (Shadow model training):  {part_b1_images.shape[0]:,} samples")
    print(f"Part B2 (Shadow model testing):   {part_b2_images.shape[0]:,} samples")
    print(f"Part C (Test set - non-members):  {part_c_images.shape[0]:,} samples")
    
    # Save splits
    print("\n" + "=" * 60)
    print("Saving data splits...")
    print("=" * 60)
    
    splits = {
        'part_a': {
            'images': part_a_images,
            'labels': part_a_labels,
            'labels_int': part_a_labels_int
        },
        'part_b1': {
            'images': part_b1_images,
            'labels': part_b1_labels,
            'labels_int': part_b1_labels_int
        },
        'part_b2': {
            'images': part_b2_images,
            'labels': part_b2_labels,
            'labels_int': part_b2_labels_int
        },
        'part_c': {
            'images': part_c_images,
            'labels': part_c_labels,
            'labels_int': part_c_labels_int
        },
        # Also save combined Part B for attack dataset creation
        'part_b': {
            'images': part_b_images,
            'labels': part_b_labels,
            'labels_int': part_b_labels_int
        }
    }
    
    output_file = os.path.join(DATA_DIR, 'data_splits.pkl')
    with open(output_file, 'wb') as f:
        pickle.dump(splits, f)
    
    print(f"Saved data splits to: {output_file}")
    
    # Verify class distribution
    print("\n" + "=" * 60)
    print("Class Distribution Verification")
    print("=" * 60)
    
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    for part_name, part_data in [('Part A', part_a_labels_int), 
                                  ('Part B1', part_b1_labels_int),
                                  ('Part B2', part_b2_labels_int),
                                  ('Part C', part_c_labels_int)]:
        print(f"\n{part_name}:")
        unique, counts = np.unique(part_data, return_counts=True)
        for cls, count in zip(unique, counts):
            print(f"  {class_names[cls]:15s}: {count:5d} ({count/len(part_data)*100:5.2f}%)")
    
    print("\n" + "=" * 60)
    print("Data splitting completed successfully!")
    print("=" * 60)

if __name__ == '__main__':
    main()
