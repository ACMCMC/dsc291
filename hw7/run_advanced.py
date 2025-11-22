"""
Run all advanced requirements.
"""
import sys

print("=" * 60)
print("Running Advanced Requirements")
print("=" * 60)

# Requirement 6: False positive analysis
print("\n" + "=" * 60)
print("Requirement 6: False Positive Analysis")
print("=" * 60)
try:
    from advanced_requirements import find_false_positives
    false_positives, all_results = find_false_positives(n_test_images=50)
    print("✓ Requirement 6 completed")
except Exception as e:
    print(f"✗ Requirement 6 failed: {e}")
    import traceback
    traceback.print_exc()

# Requirements 7-8: Text classifier training with Tinker
print("\n" + "=" * 60)
print("Requirements 7-8: Text Classifier Training (Tinker API)")
print("=" * 60)
print("Note: Make sure TINKER_API_KEY environment variable is set!")
print("Set it with: export TINKER_API_KEY=your_api_key_here")
try:
    from train_text_classifier_tinker import train_classifier_with_tinker
    training_client, sampling_client, test_results, history = train_classifier_with_tinker()
    if test_results and test_results.get('test_accuracy', 0) >= 0.95:
        print(f"✓ Requirements 7-8 completed (Accuracy: {test_results['test_accuracy']:.4f} >= 0.95)")
    elif test_results:
        print(f"⚠ Requirements 7-8 completed but accuracy {test_results.get('test_accuracy', 0):.4f} < 0.95")
    else:
        print("⚠ Requirements 7-8: Training completed but could not evaluate accuracy")
except Exception as e:
    print(f"✗ Requirements 7-8 failed: {e}")
    import traceback
    traceback.print_exc()

# Requirement 9: Text adversarial attacks
print("\n" + "=" * 60)
print("Requirement 9: Text Adversarial Attacks")
print("=" * 60)
try:
    from text_attack import test_hamlet_attacks
    test_hamlet_attacks()
    print("✓ Requirement 9 completed")
except Exception as e:
    print(f"✗ Requirement 9 failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("All advanced requirements completed!")
print("=" * 60)

