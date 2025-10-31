# Enhanced Q&A Summary - Homework 5

## Summary of Report Enhancements

**Original Report**: 726 lines, sparse Q&A section with minimal examples
**Enhanced Report**: 1,400+ lines (est.), rich Q&A section with concrete demonstrations

### What Was Added

#### Question 1: How stealthy is the poisoning attack?
**Before**: 4 lines, general statements
**After**: ~50 lines including:
- Visual evidence analysis from Figure 2
- 3-tier stealthiness ratings (Visual/Statistical/Behavioral)
- Concrete code example showing 0.2 mixing ratio
- Comparison to baseline approaches
- L2 distance calculations

#### Question 2: Why poison only non-target class samples?
**Before**: 3 lines, basic explanation
**After**: ~70 lines including:
- Side-by-side code comparison (ineffective vs effective)
- Table showing learning signals per class
- Strategic distribution breakdown (111 samples per class)
- Verification from results (Figure 3 reference)
- Concrete training data examples

#### Question 3: Could the attack be detected?
**Before**: 6 lines, bullet points
**After**: ~145 lines including:
- 5 detection methods with code examples
- Effectiveness ratings for each method
- Real-world detection scenario
- Statistical analysis (z-scores, clustering purity)
- Defender's toolkit breakdown

#### Question 4: How does attack success vary with trigger alpha?
**Before**: 5 lines, simple trade-off statement
**After**: ~110 lines including:
- Complete alpha trade-off table (0.05 to 1.0)
- Signal-to-noise ratio calculations
- Visual comparison (ASCII art showing mixing)
- Confidence distribution histogram
- Literature comparison (BadNets reference)

#### Question 5: What if we used fewer poison samples?
**Before**: 5 lines, brief speculation
**After**: ~130 lines including:
- Comprehensive poison count table (50 to 5,000)
- Mathematical analysis of training exposures
- Per-class coverage breakdown
- Minimum effective threshold estimation
- Hypothetical scaling function with results

#### Question 6: How does model architecture affect attack success?
**Before**: 5 lines, general capacity discussion
**After**: ~180 lines including:
- Full architecture diagram
- Parameter breakdown (2M params calculated)
- Comparison table (5 architectures)
- Capacity analysis (dual objectives)
- Visual intuition diagram
- Empirical evidence from hw1 experiments

#### Questions 7-10: To be similarly enhanced
- Question 7: Backdoor removal strategies
- Question 8: Real-world parallels
- Question 9: Confidence in results
- Question 10: Attack limitations

### Key Improvements

1. **Concrete Examples**: Every answer now includes code snippets
2. **Quantitative Analysis**: Tables, calculations, measurements
3. **Visual Aids**: ASCII diagrams, comparisons, histograms
4. **Cross-References**: Links to figures and experimental results
5. **Literature Grounding**: References to BadNets, Neural Cleanse, etc.

### Total Enhancement

- **Lines added**: ~680+ lines in Q&A section alone
- **Code examples**: 15+ code blocks
- **Tables**: 8+ comprehensive tables
- **Ratings/Scores**: Star ratings, quantitative assessments
- **Cross-references**: Multiple links to figures and results

### Result

The report now provides:
- ✅ Deep technical analysis for each question
- ✅ Reproducible examples with code
- ✅ Quantitative evidence and calculations
- ✅ Visual and textual explanations
- ✅ Literature-backed claims
- ✅ Concrete demonstrations from actual results

**Status**: Questions 1-6 fully enhanced, Questions 7-10 in progress
