from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Example: load all PDFs and TXTs from a folder (recursively)
data_dir = Path(r"D:\GIT_Projects\Agentic-AI\doc")  # use a Windows path if needed

# PDFs via PyPDFLoader (recommended for reliability)
pdf_loader = DirectoryLoader(
    str(data_dir),
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,         # each file -> list[Document] with page-level splits
    show_progress=True
)

# Plain text & markdown
txt_loader = DirectoryLoader(
    str(data_dir),
    glob="**/*.txt",
    loader_cls=lambda p: TextLoader(p, encoding="utf-8"),
    show_progress=True
)
md_loader = DirectoryLoader(
    str(data_dir),
    glob="**/*.md",
    loader_cls=lambda p: TextLoader(p, encoding="utf-8"),
    show_progress=True
)

# Good general-purpose settings (tweak to your average paragraph size)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50,
    # The split order goes from finer to coarser boundaries:
    separators=["\n\n", "\n", "。", "。", " ", ""],  # include language-appropriate boundaries if needed
)

docs = []
for loader in (pdf_loader, txt_loader, md_loader):
    docs.extend(loader.load())

print(f"Loaded {len(docs)} raw documents")

chunks = text_splitter.split_documents(docs)
print(f"Produced {len(chunks)} chunks")
for ch in chunks:
    print(ch.page_content[:200], "...\n", ch.metadata)
# Each item is a langchain.schema.Document with .page_content and .metadata
