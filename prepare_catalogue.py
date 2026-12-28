import pathlib
import pandas as pd

DATA = pathlib.Path(__file__).parent / "data" / "fashion"

products = pd.read_csv(DATA / "styles.csv", on_bad_lines="skip")
products = products[products["masterCategory"].isin(["Apparel", "Accessories", "Footwear"])]
products = products[products["subCategory"] != "Innerwear"]

has_image = products["id"].apply(lambda i: (DATA / "images" / f"{i}.jpg").exists())
products = products[has_image]

products.to_csv(DATA / "catalogue.csv", index=False)
print("Products kept:", len(products))
print(products["masterCategory"].value_counts())