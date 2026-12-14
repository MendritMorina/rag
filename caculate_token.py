import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
total = sum(len(enc.encode(d.page_content)) for d in docs)
print("faqe:", len(docs), "tokena:", total)
