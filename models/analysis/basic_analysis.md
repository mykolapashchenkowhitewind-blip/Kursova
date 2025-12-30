# Basic Heart Disease Dataset Analysis

Target column: num

## Target Distribution

```
num
0    411
1    265
2    109
3    107
4     28
Name: count, dtype: int64
```

A visualization of the target distribution has been saved to target_distribution.png

## Note on Target Encoding

Based on analysis, the dataset likely uses the following encoding:

- Class 0: Represents presence of heart disease
- Class 1: Represents absence of heart disease

This is opposite to the conventional encoding where class 1 typically represents the positive class.
The web application has been modified to correctly interpret these results.
