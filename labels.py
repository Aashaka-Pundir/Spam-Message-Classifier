if not raw.empty:
    import matplotlib.pyplot as plt
    display(raw["label"].value_counts().rename_axis("label").to_frame("count"))
    raw["characters"] = raw["message"].str.len()
    display(raw.groupby("label")["characters"].describe().round(1))
    raw["label"].value_counts().plot(kind="bar", color=["#57e0c3", "#ff7487"], title="UCI SMS label counts")
    plt.ylabel("Messages")
    plt.show()
    print("Label scope: ham/spam only. Promotional, phishing and financial subcategories require separately labeled data; current mappings remain experimental.")
    display(raw.groupby("label").head(3)[["label", "message"]])
