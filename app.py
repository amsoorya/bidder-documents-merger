import io
import json
import os
import re
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz
import streamlit as st

try:
    import rarfile
except ImportError:
    rarfile = None


def configure_rar_tools() -> None:
    """Point rarfile at UnRAR/7-Zip installs that are not on PATH (common on Windows)."""
    if rarfile is None or os.name != "nt":
        return

    program_dirs = [
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
    ]
    for program_dir in program_dirs:
        unrar = Path(program_dir) / "WinRAR" / "UnRAR.exe"
        if unrar.is_file():
            rarfile.UNRAR_TOOL = str(unrar)
            break
    for program_dir in program_dirs:
        sevenzip = Path(program_dir) / "7-Zip" / "7z.exe"
        if sevenzip.is_file():
            rarfile.SEVENZIP_TOOL = str(sevenzip)
            break

    try:
        rarfile.tool_setup(force=True)
    except rarfile.RarCannotExec:
        pass


configure_rar_tools()


TARGET_EXTENSIONS = {".pdf"}
MAX_DEPTH = int(os.getenv("PREPROCESSING__ARCHIVE_MAX_DEPTH", "50"))
MERGED_DOCUMENT_NAME = os.getenv(
    "PREPROCESSING__BIDDER_DOCUMENTS_NAME",
    "BIDDER_DOCUMENTS",
)


@dataclass(slots=True)
class ExtractedFile:
    path: str
    filename: str
    data: bytes


def natural_path_sort_key(path: str) -> list[tuple[int, int | str]]:
    return [
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", str(path or ""))
        if part
    ]


def all_filename_sort_key(filename: str) -> tuple[list[tuple], str]:
    parts = []
    for part in re.split(r"(\d+)", str(filename or "")):
        if not part:
            continue
        if part.isdigit():
            parts.append((0, int(part), part))
        else:
            parts.append((1, part.casefold()))
    return parts, str(filename or "")


def iter_zip_members(data: bytes) -> Iterable[ExtractedFile]:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            with zf.open(info) as member:
                yield ExtractedFile(
                    path=info.filename,
                    filename=os.path.basename(info.filename),
                    data=member.read(),
                )


def iter_rar_members(data: bytes) -> Iterable[ExtractedFile]:
    if rarfile is None:
        raise RuntimeError("rarfile is not installed, so .rar files cannot be read")

    with rarfile.RarFile(io.BytesIO(data)) as rf:
        for info in rf.infolist():
            if info.is_dir():
                continue
            with rf.open(info) as member:
                yield ExtractedFile(
                    path=info.filename,
                    filename=os.path.basename(info.filename),
                    data=member.read(),
                )


def iter_container_members(name: str, data: bytes) -> Iterable[ExtractedFile] | None:
    extension = os.path.splitext(name)[1].lower()
    if extension == ".zip":
        return iter_zip_members(data)
    if extension == ".rar":
        return iter_rar_members(data)
    return None


def extract_files(root_name: str, root_bytes: bytes) -> list[ExtractedFile]:
    extracted: list[ExtractedFile] = []

    def extract(logical_path: str, name: str, data: bytes, depth: int) -> None:
        if depth >= MAX_DEPTH:
            st.warning(f"Maximum nesting depth reached at {logical_path}")
            return

        extension = os.path.splitext(name)[1].lower()
        if extension in TARGET_EXTENSIONS:
            extracted.append(
                ExtractedFile(
                    path=logical_path,
                    filename=os.path.basename(name),
                    data=data,
                )
            )
            return

        members = iter_container_members(name, data)
        if members is None:
            return

        try:
            for child in members:
                try:
                    extract(
                        logical_path=f"{logical_path}/{child.path}",
                        name=child.filename,
                        data=child.data,
                        depth=depth + 1,
                    )
                except Exception as exc:
                    st.error(f"Failed extracting child {child.path} from {logical_path}: {exc}")
        except Exception as exc:
            st.error(f"Failed extracting {logical_path}: {exc}")

    extract(logical_path=root_name, name=root_name, data=root_bytes, depth=0)
    return sorted(extracted, key=lambda file: natural_path_sort_key(file.path))


def build_extracted_filename(filename: str, counter: int) -> str:
    file_stem, extension = os.path.splitext(filename)
    return f"{file_stem}_{counter}{extension}"


def preprocess_uploaded_files(uploaded_files) -> tuple[list[tuple[str, bytes]], list[dict]]:
    all_pdf_documents: list[tuple[str, bytes]] = []
    all_file_records: list[dict] = []
    extracted_file_counter = 0

    for uploaded_file in uploaded_files:
        root_name = uploaded_file.name
        root_bytes = uploaded_file.getvalue()
        extracted = extract_files(root_name=root_name, root_bytes=root_bytes)

        for file in extracted:
            extracted_file_counter += 1
            saved_filename = build_extracted_filename(
                file.filename,
                counter=extracted_file_counter,
            )
            all_pdf_documents.append((saved_filename, file.data))
            all_file_records.append(
                {
                    "counter_sequence": extracted_file_counter,
                    "source_path": file.path,
                    "original_filename": file.filename,
                    "saved_filename": saved_filename,
                }
            )

    paired_records = list(zip(all_file_records, all_pdf_documents, strict=True))
    paired_records.sort(key=lambda pair: all_filename_sort_key(pair[1][0]))

    pdf_documents: list[tuple[str, bytes]] = []
    file_records: list[dict] = []
    for all_sort_sequence, (file_record, pdf_document) in enumerate(
        paired_records,
        start=1,
    ):
        file_records.append(
            {
                "all_sort_sequence": all_sort_sequence,
                **file_record,
            }
        )
        pdf_documents.append(pdf_document)

    return pdf_documents, file_records


def build_merged_bidder_documents_pdf(
    pdf_documents: list[tuple[str, bytes]],
) -> tuple[bytes | None, list[dict]]:
    if not pdf_documents:
        return None, []

    merged_document = fitz.open()
    page_records: list[dict] = []
    cumulative_page = 1

    try:
        for filename, pdf_bytes in pdf_documents:
            try:
                with fitz.open(stream=pdf_bytes, filetype="pdf") as source_document:
                    page_count = source_document.page_count
                    if page_count <= 0:
                        st.warning(f"Skipping {filename}: PDF has no pages")
                        continue

                    merged_document.insert_pdf(source_document)
                    page_records.append(
                        {
                            "filename": filename,
                            "start_page": cumulative_page,
                            "page_count": page_count,
                            "end_page": cumulative_page + page_count - 1,
                        }
                    )
                    cumulative_page += page_count
            except Exception as exc:
                st.error(f"Could not merge '{filename}': {exc}")

        if merged_document.page_count == 0:
            return None, []

        merged_document.set_metadata({"title": MERGED_DOCUMENT_NAME})
        return merged_document.tobytes(), page_records
    finally:
        merged_document.close()


@dataclass(slots=True)
class UploadedBytes:
    name: str
    data: bytes

    def getvalue(self) -> bytes:
        return self.data


@st.cache_data(show_spinner=False, max_entries=4)
def process_uploads(
    uploads: tuple[tuple[str, bytes], ...],
) -> tuple[bytes | None, list[dict], list[dict]]:
    """Extract and merge once per upload set instead of on every widget rerun."""
    pdf_documents, file_records = preprocess_uploaded_files(
        [UploadedBytes(name, data) for name, data in uploads]
    )
    merged_pdf, page_records = build_merged_bidder_documents_pdf(pdf_documents)
    return merged_pdf, file_records, page_records


def safe_pdf_filename(name: str) -> str:
    cleaned_name = re.sub(r"[^\w.\- ]+", "_", name.strip())
    cleaned_name = re.sub(r"\s+", " ", cleaned_name).strip(" .")
    if not cleaned_name:
        cleaned_name = MERGED_DOCUMENT_NAME
    if not cleaned_name.lower().endswith(".pdf"):
        cleaned_name = f"{cleaned_name}.pdf"
    return cleaned_name


def build_order_manifest(
    bidder_name: str,
    file_records: list[dict],
    page_records: list[dict],
) -> bytes:
    manifest = {
        "output_pdf": safe_pdf_filename(bidder_name),
        "extracted_pdf_order": file_records,
        "merged_page_ranges": page_records,
    }
    return json.dumps(manifest, indent=2).encode("utf-8")


st.set_page_config(page_title="Bidder Documents Merger", layout="wide")
st.title("Bidder Documents Merger")

uploaded_files = st.file_uploader(
    "Upload bidder archive files",
    type=["zip", "rar", "pdf"],
    accept_multiple_files=True,
)

bidder_name = st.text_input(
    "Bidder name",
    placeholder="Example: ABC Industries",
)

st.caption(
    "Order: extract and rename PDFs with counters, treat those names as the ALL folder, "
    "number-aware/case-aware sort the ALL filenames, then merge in that sorted order."
)

if uploaded_files:
    with st.spinner("Extracting and merging PDFs..."):
        merged_pdf, file_records, page_records = process_uploads(
            tuple((file.name, file.getvalue()) for file in uploaded_files)
        )

    left, right = st.columns(2)
    with left:
        st.subheader("Extracted PDF Order")
        st.dataframe(file_records, width="stretch", hide_index=True)
    with right:
        st.subheader("Merged Page Ranges")
        st.dataframe(page_records, width="stretch", hide_index=True)

    if merged_pdf:
        output_name = safe_pdf_filename(bidder_name or MERGED_DOCUMENT_NAME)
        download_col, manifest_col = st.columns(2)
        with download_col:
            st.download_button(
                "Download merged PDF",
                data=merged_pdf,
                file_name=output_name,
                mime="application/pdf",
            )
        with manifest_col:
            st.download_button(
                "Download order manifest",
                data=build_order_manifest(
                    bidder_name or MERGED_DOCUMENT_NAME, file_records, page_records
                ),
                file_name=f"{Path(output_name).stem}_order_manifest.json",
                mime="application/json",
            )
        st.success(f"Merged {len(page_records)} readable PDF file(s).")
    else:
        st.warning("No readable PDF pages were found.")
else:
    st.info("Upload one or more .zip, .rar, or .pdf files to build the merged PDF.")
