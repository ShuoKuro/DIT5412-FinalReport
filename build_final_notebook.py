from phishing_url.final_notebook import build_notebook, count_notebook_markdown_words


if __name__ == "__main__":
    path = build_notebook(".")
    words = count_notebook_markdown_words(path)
    if words <= 1000:
        raise RuntimeError("Markdown word count does not exceed 1,000: {}".format(words))
    print("Notebook created: {}".format(path))
    print("Markdown English words: {}".format(words))
