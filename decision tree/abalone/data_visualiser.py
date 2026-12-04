import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

"""
Here we visualise some aspects of the abalone data set.
First the data is read then we show the ring distribution then correlation between features
The graphs are stored in /output/abalone
"""

abalone_data = pd.read_csv('../data/abalone.csv')

# distribution of rings
plt.figure(figsize=(12, 5))
sns.countplot(
    data=abalone_data,
    x="Rings",
    color="steelblue"
)

plt.title("Distribution of Abalone Rings")
plt.xlabel("Number of Rings")
plt.ylabel("Number of Samples")
plt.savefig("../output/abalone/ring_distribution.png")

# show correlation between number of rings and individual features
features = abalone_data.copy().drop(columns=['Rings', 'Sex']).columns.values.tolist()

for feature in features:
    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=abalone_data,
        x=feature,
        y="Rings",
        alpha=0.5
    )

    plt.title(f"Relationship Between {feature} and Rings")
    plt.xlabel(feature)
    plt.ylabel("Number of Rings")
    plt.savefig(f"../output/abalone/relations/{feature}_vs_rings.png")

sexless = abalone_data.copy().drop(columns='Sex')
# create a correlation map
plt.figure(figsize=(11, 8))

sns.heatmap(
    sexless.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Between Abalone Features")

plt.savefig(f"../output/abalone/correlation_map.png")

