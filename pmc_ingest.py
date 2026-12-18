# ──────────────────────────────────────────────────────────────────────────────
# pmc_ingest.py  –  Fetch & search open-access PMC articles (BioC + E-utilities)
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

import requests

BIOC_BASE = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json"
ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

HEADERS = {
    "User-Agent": "PMC-Educational-RAG/1.1 (small interactive usage)",
    "Accept": "application/json, text/xml;q=0.9, */*;q=0.8",
}


def normalize_pmcid(pmcid: str) -> str:
    cleaned = pmcid.strip().upper()
    if cleaned.isdigit():
        cleaned = f"PMC{cleaned}"
    if not re.fullmatch(r"PMC[0-9]{1,12}", cleaned):
        raise ValueError("Enter a valid PMC ID such as PMC6267067")
    return cleaned


def search_pmc_articles(query: str, retmax: int = 5) -> List[Dict[str, str]]:
    """
    Search PMC by keyword or topic (e.g. 'high pressure') and return candidate
    open-access articles with PMCID, title, publication date, journal, and URL.
    """
    cleaned = " ".join(query.strip().split())
    if not cleaned:
        return []

    limit = max(1, min(int(retmax), 10))
    search_resp = requests.get(
        ESEARCH_URL,
        params={
            "db": "pmc",
            "term": f"({cleaned}) AND open access[filter]",
            "retmode": "json",
            "retmax": limit,
            "sort": "relevance",
        },
        timeout=25,
        headers=HEADERS,
    )
    search_resp.raise_for_status()
    id_list = search_resp.json().get("esearchresult", {}).get("idlist", [])
    if not id_list:
        return []

    time.sleep(0.35)
    summary_resp = requests.get(
        ESUMMARY_URL,
        params={
            "db": "pmc",
            "id": ",".join(str(x) for x in id_list),
            "retmode": "json",
        },
        timeout=25,
        headers=HEADERS,
    )
    summary_resp.raise_for_status()
    summary_map = summary_resp.json().get("result", {})

    suggestions: List[Dict[str, str]] = []
    for num_id in id_list:
        item = summary_map.get(str(num_id))
        if not isinstance(item, dict):
            continue
        pmcid = f"PMC{num_id}"
        title = re.sub(r"<[^>]+>", "", str(item.get("title") or f"Article {pmcid}")).strip()
        suggestions.append({
            "pmcid": pmcid,
            "title": title,
            "pubdate": str(item.get("pubdate") or ""),
            "journal": str(item.get("source") or ""),
            "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        })
    return suggestions


def _fetch_bioc_article(pmcid: str) -> Tuple[str, Dict[str, str]]:
    response = requests.get(
        f"{BIOC_BASE}/{pmcid}/unicode",
        timeout=35,
        headers=HEADERS,
    )
    response.raise_for_status()
    data = response.json()

    if isinstance(data, list):
        articles = data
    elif isinstance(data, dict):
        articles = data.get("documents", [])
    else:
        raise ValueError(f"Unexpected BioC response format for {pmcid}.")

    if not articles or not isinstance(articles[0], dict):
        raise ValueError(f"{pmcid} is not available through the PMC Open Access BioC API.")

    article = articles[0]
    passages = article.get("passages", [])
    if not isinstance(passages, list) or not passages:
        raise ValueError(f"No readable passages found in {pmcid}.")

    raw_meta = article.get("infons")
    meta = raw_meta if isinstance(raw_meta, dict) else {}

    title = ""
    section_blocks: List[str] = []

    for passage in passages:
        if not isinstance(passage, dict):
            continue
        text = (passage.get("text") or "").strip()
        raw_info = passage.get("infons")
        info = raw_info if isinstance(raw_info, dict) else {}
        typ = (str(info.get("section_type", "")) + " " + str(info.get("type", ""))).upper()
        if "TITLE" in typ and text and not title:
            title = text
        if not text or "REF" in typ or "ACK" in typ:
            continue
        section_name = str(info.get("section_type", "BODY")).upper()
        section_blocks.append(f"[{section_name}]\n{text}")

    if not section_blocks:
        raise ValueError(f"{pmcid} contains no usable text.")

    title = title or f"Article {pmcid}"
    source_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    license_info = str(meta.get("license", "Not provided by BioC response"))

    return "\n\n".join(section_blocks), {
        "pmcid": pmcid,
        "title": title,
        "url": source_url,
        "license": license_info,
    }


def _fetch_efetch_xml_fallback(pmcid: str) -> Tuple[str, Dict[str, str]]:
    numeric_id = pmcid.removeprefix("PMC")
    response = requests.get(
        EFETCH_URL,
        params={"db": "pmc", "id": numeric_id, "retmode": "xml"},
        timeout=35,
        headers=HEADERS,
    )
    response.raise_for_status()

    root = ET.fromstring(response.content)
    article = root.find(".//article")
    if article is None:
        raise ValueError(f"No XML article body found for {pmcid}.")

    title_el = article.find(".//front//article-meta//title-group//article-title")
    title = "".join(title_el.itertext()).strip() if title_el is not None else f"Article {pmcid}"

    blocks: List[str] = []
    for abstract_el in article.findall(".//front//article-meta//abstract"):
        txt = " ".join("".join(abstract_el.itertext()).split())
        if txt:
            blocks.append(f"[ABSTRACT]\n{txt}")

    for sec_el in article.findall(".//body//sec"):
        sec_title_el = sec_el.find("./title")
        sec_name = (
            " ".join("".join(sec_title_el.itertext()).split()).upper()
            if sec_title_el is not None
            else "BODY"
        )
        paras = [
            " ".join("".join(p.itertext()).split())
            for p in sec_el.findall("./p")
        ]
        paras = [p for p in paras if p]
        if paras:
            blocks.append(f"[{sec_name}]\n" + "\n".join(paras))

    if not blocks:
        body_el = article.find(".//body")
        if body_el is not None:
            fallback_txt = " ".join("".join(body_el.itertext()).split())
            if fallback_txt:
                blocks.append(f"[BODY]\n{fallback_txt}")

    if not blocks:
        raise ValueError(f"No readable XML text found for {pmcid}.")

    license_el = article.find(".//permissions//license//p")
    license_info = (
        " ".join("".join(license_el.itertext()).split())
        if license_el is not None
        else "PMC XML fallback (license not specified)"
    )

    return "\n\n".join(blocks), {
        "pmcid": pmcid,
        "title": title or f"Article {pmcid}",
        "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        "license": license_info,
    }


def fetch_pmc_article(pmcid: str) -> Tuple[str, Dict[str, str]]:
    """
    Fetch an open-access PMC article via BioC JSON, falling back to E-utilities
    XML if BioC has no readable passages or returns an empty payload.
    """
    normalized = normalize_pmcid(pmcid)
    try:
        return _fetch_bioc_article(normalized)
    except Exception as bioc_exc:
        try:
            time.sleep(0.35)
            return _fetch_efetch_xml_fallback(normalized)
        except Exception as xml_exc:
            raise ValueError(
                f"{normalized} failed in BioC ({bioc_exc}) and XML fallback ({xml_exc}). "
                f"Check https://pmc.ncbi.nlm.nih.gov/articles/{normalized}/ or upload the PDF."
            ) from xml_exc