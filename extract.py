import re
from pathlib import Path

import pdftotext

INPUT_DIR = Path("files")
OUTPUT_DIR = Path("cleaned_text")

# Transcript rows look like: "02 17 05 13    CC     Jim, that's - -"
# The scan often misreads digits (0 as O, 1 as l), so allow those characters too.
TIME_PART = r"[\dOoQlI|\]_\[;]{2}"
TRANSCRIPT_ROW = re.compile(
    rf"^\s*({TIME_PART}(?:\s+{TIME_PART}){{3}})\s+(\S{{1,8}}(?: \S{{1,5}})?)(?:\s{{2,}}(.*))?$"
)
DIGIT_FIXES = str.maketrans("OoQlI|]", "0001111")
SPEAKER_FIXES = {"CMl°": "CMP", "C_[P": "CMP", "LRE°": "LMP"}

# Commentary rows look like: "       CAPCOM         Go ahead, Jack."
COMMENTARY_ROW = re.compile(r"^\s{3,}([A-Z][A-Z/]+(?: [A-Z]+)?)\s{4,}(\S.*)$")

# Printed page furniture that adds nothing to the text.
PAGE_FURNITURE = re.compile(
    r"^(END OF TAPE|Tape \S+|Page \d+|Day \d+( \d+)?|UNCLASSIFIED|CONFIDENTIAL)$", re.I
)


def extract_text_from_pdf(pdf_path):
    with open(pdf_path, "rb") as f:
        # physical=True keeps the page layout, so speech stays next to its speaker.
        pdf = pdftotext.PDF(f, physical=True)

    return [
        {"source": str(pdf_path), "page": number, "text": text}
        for number, text in enumerate(pdf, start=1)
    ]


def collapse_spaces(text):
    return re.sub(r"\s+", " ", text).strip()


def is_noise(line):
    """True for scan specks such as ':::::::' (but not '...' or '- -', which have meaning)."""
    if re.fullmatch(r"[.]{3,4}|[*]{3}|-( -)?", line):
        return False
    characters = line.replace(" ", "")
    return sum(c.isalnum() for c in characters) < len(characters) / 2


def join_lines(lines):
    """Join wrapped lines, mending words split across them ('space-' + 'craft')."""
    text = ""
    for line in lines:
        if re.search(r"[a-z]-$", text) and line[:1].islower():
            text = text[:-1] + line
        else:
            text = f"{text} {line}".strip()
    return text


def clean_page(text):
    """Turn one page of raw PDF text into one paragraph per speaker turn."""
    raw_lines = text.replace("\f", "").splitlines()
    is_transcript = any(TRANSCRIPT_ROW.match(line) for line in raw_lines)
    is_commentary = "MISSION COMMENTARY" in collapse_spaces(text[:300])

    paragraphs = []
    start_new = True
    for raw in raw_lines:
        line = collapse_spaces(raw)
        if not line:
            # Blank lines separate turns in the transcripts, but not in the commentary.
            start_new = start_new or not is_commentary
            continue
        if PAGE_FURNITURE.match(line):
            continue

        if is_transcript and (row := TRANSCRIPT_ROW.match(raw)):
            time, speaker, speech = row.groups()
            time = collapse_spaces(time).translate(DIGIT_FIXES)
            speaker = SPEAKER_FIXES.get(speaker, speaker)
            paragraphs.append([f"[{time}] {speaker}:", collapse_spaces(speech or "")])
            start_new = False
            continue
        if is_noise(line):
            continue

        if is_commentary:
            if "MISSION COMMENTARY" in line:
                paragraphs.append([line])
                start_new = True
                continue
            if row := COMMENTARY_ROW.match(raw):
                paragraphs.append([f"{row[1]}:", collapse_spaces(row[2])])
                start_new = False
                continue
            start_new = start_new or raw.startswith("    ")
        elif not is_transcript:
            # Title pages and glossaries: keep the original line breaks.
            start_new = True

        if start_new:
            paragraphs.append([line])
        else:
            paragraphs[-1].append(line)
        start_new = False

    separator = "\n\n" if is_transcript or is_commentary else "\n"
    return separator.join(join_lines(lines) for lines in paragraphs)


def write_pages(pages, output_path):
    with open(output_path, "w", encoding="utf-8") as file:
        for page in pages:
            file.write(f"=== {page['source']} | page {page['page']} ===\n\n")
            file.write(clean_page(page["text"]) + "\n\n")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    for pdf_path in sorted(INPUT_DIR.glob("*.pdf")):
        pages = extract_text_from_pdf(pdf_path)
        output_path = OUTPUT_DIR / f"{pdf_path.stem}-text.txt"
        write_pages(pages, output_path)
        print(f"{pdf_path} -> {output_path} ({len(pages)} pages)")


if __name__ == "__main__":
    main()
