import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set(style="whitegrid")

# 1) Load & Inspect Data

df = pd.read_csv("SuperMarket Analysis.csv")

print("First 5 rows:")
print(df.head())
 
print("\nData info:")
print(df.info())

print("\nDescriptive statistics:")
print(df.describe())

# 2) Data Cleaning

print("\nMissing values per column:")
print(df.isna().sum())

df['Date'] = pd.to_datetime(df['Date'])

print("\nData types after converting Date:")
print(df.dtypes)

# 3) Exploratory Analysis

categorical_cols = ['Branch', 'Customer type', 'Gender', 'Payment']

numeric_cols = ['Unit price', 'Quantity', 'Tax 5%', 'Sales', 'cogs', 'gross margin percentage', 'gross income', 'Rating']

print("\nBasic statistics for numeric columns:")
print(df[numeric_cols].agg(['mean', 'median', 'min', 'max']))

plt.figure(figsize=(6,4))
df['Branch'].value_counts().plot(kind='bar', color='skyblue')
plt.title('Branch Frequency')
plt.xlabel('Branch')
plt.ylabel('Count')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='Branch', y='Sales', data=df)
plt.title('Total Sales Distribution per Branch')
plt.show()

plt.figure(figsize=(6,4))
df['Customer type'].value_counts().plot(kind='bar', color='orange')
plt.title('Customer Type Frequency')
plt.xlabel('Customer type')
plt.ylabel('Count')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='Customer type', y='Sales', data=df)
plt.title('Total Sales Distribution by Customer Type')
plt.show()

plt.figure(figsize=(6,4))
df['Gender'].value_counts().plot(kind='bar', color='green')
plt.title('Gender Frequency')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='Gender', y='Sales', data=df)
plt.title('Total Sales Distribution by Gender')
plt.show()

plt.figure(figsize=(6,4))
df['Payment'].value_counts().plot(kind='bar', color='purple')
plt.title('Payment Method Frequency')
plt.xlabel('Payment Method')
plt.ylabel('Count')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='Payment', y='Sales', data=df)
plt.title('Total Sales Distribution by Payment Method')
plt.show()

sales_by_date = df.groupby('Date')['Sales'].sum()

plt.figure(figsize=(10,4))
sales_by_date.plot(kind='line')
plt.title('Total Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Total Sales')
plt.show()

rating_by_date = df.groupby('Date')['Rating'].mean()

plt.figure(figsize=(10,4))
rating_by_date.plot(kind='line', color='red')
plt.title('Average Rating Over Time')
plt.xlabel('Date')
plt.ylabel('Average Rating')
plt.show()

plt.figure(figsize=(6,4))
plt.scatter(df['Rating'], df['Sales'], alpha=0.5)
plt.title('Sales vs Rating')
plt.xlabel('Rating')
plt.ylabel('Total Sales')
plt.show()

corr = df[numeric_cols].corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap of Numeric Variables')
plt.show()

plt.figure(figsize=(10,5))
sns.boxplot(x='Product line', y='gross income', data=df)
plt.title('Gross Income by Product Line')
plt.xticks(rotation=45)
plt.show()

# 4) Sales & Revenue Analysis

branch_revenue = df.groupby('Branch')['gross income'].sum()
print("\nBranch revenue (sum of gross income):")
print(branch_revenue)

product_stats = df.groupby('Product line')[['Sales', 'gross income']].agg(['mean', 'sum'])
print("\nProduct line statistics (Sales and gross income):")
print(product_stats)

print("\nCorrelation matrix for revenue-related numeric cBrancholumns:")
print(corr)

# 6) Advanced Questions 

# Q1:
highest_branch = branch_revenue.idxmax()
print("\nQ1: Branch with highest revenue:", highest_branch)
print("Revenue:", branch_revenue[highest_branch])

# Q2: 
customer_spending = df.groupby('Customer type')['Sales'].mean()
print("\nQ2: Average spending by customer type:")
print(customer_spending)

if customer_spending['Member'] > customer_spending['Normal']:
    print("Members spend more on average than normal customers.")
else:
    print("Normal customers spend more on average than members (or they are similar).")

# Q3:  

payment_counts = df['Payment'].value_counts()
print("\nQ3: Payment method usage counts:")
print(payment_counts)

most_used_payment = payment_counts.idxmax()
print("Most used payment method:", most_used_payment)
print("Possible reason: It may be more convenient or popular among customers.")

# Q4:
rating_by_product = df.groupby('Product line')['Rating'].mean()
print("\nQ4: Average rating by product line:")
print(rating_by_product)

best_rated_product_line = rating_by_product.idxmax()
print("Product line with highest average rating:", best_rated_product_line)

# Q5: 
unit_quantity_corr = df['Unit price'].corr(df['Quantity'])
print("\nQ5: Correlation between unit price and quantity:", unit_quantity_corr)

if unit_quantity_corr > 0:
    print("There is a positive relationship: higher unit price tends to be associated with higher quantity (but may be weak).")
elif unit_quantity_corr < 0:
    print("There is a negative relationship: higher unit price tends to be associated with lower quantity (but may be weak).")
else:
    print("There is almost no relationship between unit price and quantity.")
