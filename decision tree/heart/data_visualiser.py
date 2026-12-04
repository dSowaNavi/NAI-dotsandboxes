import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

"""
Here we visualise some aspects of the heart data set.
First the data is read then we show the target feature distribution then correlation between features
The graphs are stored in /output/heart
"""

# read data from csv file
heart_data = pd.read_csv('../data/heart.csv')


plt.figure(figsize=(6, 4))
sns.countplot(data=heart_data, x="target")

# show distribution of target feature
plt.title("Distribution of Target Classes")
plt.xlabel("Target")
plt.ylabel("Number of observations")
plt.xticks([0, 1], ["0", "1"])
plt.savefig("../output/heart/ring_distribution.png")


# show correlation between features
plt.figure(figsize=(12, 9))

correlation = heart_data.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("../output/heart/correlation_heatmap.png")