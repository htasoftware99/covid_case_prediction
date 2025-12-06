import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("owid-covid-data.csv")
print(df.head())

df_spain = df[df["location"] == "Spain"][["date", "new_cases"]]
print(df_spain.head())

df_spain["date"] = pd.to_datetime(df_spain["date"])
print(df_spain.info())

print(df_spain.isnull().sum())

df_spain["new_cases"] = df_spain["new_cases"].fillna(0)
print(df_spain.isnull().sum())

print(df_spain.describe())

plt.figure()
plt.plot(df_spain["date"], df_spain["new_cases"], color = "blue", linewidth = 1)
plt.title("Spain COVID-19 Daily New Case Numbers")
plt.xlabel("Date")
plt.ylabel("New Case Numbers")
plt.grid(True)
plt.tight_layout()
plt.show()

df_spain.to_csv("spain_new_cases.csv", index = False)