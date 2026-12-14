from rag import read_pdf_file, generate_id, model, vectorestore
from langchain_text_splitters import RecursiveCharacterTextSplitter


def main():
    docs = read_pdf_file("symptoms.pdf")

    print(len(docs))
    print(docs[0])

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110, chunk_overlap=10)

    chunks = splitter.split_documents(docs)

    print(len(chunks))
    print(chunks[0])

    vectorestore.add_documents(chunks, ids=generate_id(chunks))

    all_docs = vectorestore.get(
        include=["metadatas", "documents"])
    print(len(all_docs["documents"]))
    print(all_docs["documents"][0])

    while True:
        user_input = input(
            "Ask something: (type 'q' to terminate): ").strip().lower()

        if user_input == "q":
            print("Good luck")
            break

        retrieved_chunks = vectorestore.similarity_search_with_score(
            user_input, k=3)

        for i, chunk in enumerate(retrieved_chunks):
            print(f'---chunk {i} ----- \n')
            print(f"Score: {chunk[1]:.3f}")
            print(f"MetaData: source {chunk[0].metadata['source']}")
            print(f"Page: {chunk[0].metadata['page']}\n")
            print(f"{chunk[0].page_content[:200]}\n")


if __name__ == "__main__":
    main()
