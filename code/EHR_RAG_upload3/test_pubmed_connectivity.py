#!/usr/bin/env python3
"""Verify a compute node can reach NCBI E-utilities and our API key works.
Prints results to stdout; the wrapper sbatch sends both stdout/stderr to logs/.
"""
from __future__ import annotations
import os
import time
import xml.etree.ElementTree as ET

import requests


def main():
    api_key = os.environ.get("NCBI_API_KEY", "")
    print(f"Using API key: {('present' if api_key else 'MISSING')}")
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    # 1. esearch
    query = "acute kidney injury prognosis"
    print(f"\n[esearch] query='{query}'")
    t0 = time.time()
    r = requests.get(
        f"{base}/esearch.fcgi",
        params={
            "db": "pubmed",
            "term": query,
            "retmax": 2,
            "retmode": "json",
            "api_key": api_key,
        },
        timeout=15,
    )
    dt = time.time() - t0
    print(f"  HTTP {r.status_code}  {dt:.2f}s")
    js = r.json()
    pmids = js["esearchresult"]["idlist"]
    print(f"  PMIDs: {pmids}")
    print(f"  totalcount: {js['esearchresult']['count']}")

    # 2. efetch
    print(f"\n[efetch] PMIDs={pmids}")
    t0 = time.time()
    r2 = requests.get(
        f"{base}/efetch.fcgi",
        params={
            "db": "pubmed",
            "id": ",".join(pmids),
            "rettype": "abstract",
            "retmode": "xml",
            "api_key": api_key,
        },
        timeout=30,
    )
    dt = time.time() - t0
    print(f"  HTTP {r2.status_code}  {dt:.2f}s  bytes={len(r2.text)}")
    root = ET.fromstring(r2.text)
    n = 0
    for art in root.findall(".//PubmedArticle"):
        n += 1
        title = (art.findtext(".//ArticleTitle") or "").strip()
        abs_text = (art.findtext(".//Abstract/AbstractText") or "").strip()
        print(f"\n  --- Article {n} ---")
        print(f"  Title: {title[:200]}")
        print(f"  Abstract[:300]: {abs_text[:300]}...")

    # 3. Rate-limit pulse: 5 quick queries to check throughput
    print("\n[rate test] 5 successive esearch calls")
    pulses = []
    for i, q in enumerate([
        "sepsis mortality risk",
        "vancomycin nephrotoxicity",
        "ICU readmission",
        "diabetes hospital length of stay",
        "pneumonia 30 day readmission",
    ]):
        t0 = time.time()
        r3 = requests.get(
            f"{base}/esearch.fcgi",
            params={
                "db": "pubmed", "term": q, "retmax": 1,
                "retmode": "json", "api_key": api_key,
            },
            timeout=10,
        )
        dt = time.time() - t0
        pulses.append((q, r3.status_code, dt))
        print(f"  {i+1}. '{q}': HTTP {r3.status_code}  {dt:.2f}s")
    print(f"\nTotal pulses: {len(pulses)}, all OK: "
          f"{all(s == 200 for _, s, _ in pulses)}")
    print("\nConnectivity test complete.")


if __name__ == "__main__":
    main()
