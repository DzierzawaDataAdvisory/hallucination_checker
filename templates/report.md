# Verifikationsbericht

**Geprüft:** {{ summary.total or 0 }} Quellen

- ✓ Verifiziert: {{ summary.verified or 0 }}
- ⚠ Abweichungen: {{ summary.mismatch or 0 }}
- ✗ Nicht gefunden: {{ summary.not_found or 0 }}
- – Übersprungen: {{ summary.skipped or 0 }}
{% if run_config %}

## Lauf-Konfiguration

- LLM-Modell: `{{ run_config.llm_model }}`
- LLM-Endpoint: `{{ run_config.llm_base_url }}`
- Temperatur: {{ run_config.llm_temperature }}
- Konfidenzschwelle: {{ run_config.fuzzy_match_threshold }}
- API-Retries: {{ run_config.max_api_retries }}
- LLM-JSON-Retries: {{ run_config.llm_json_max_retries }}
{% endif %}
{% if timings %}

## Laufzeit

- Gesamtdauer (Wall-Clock): {{ timings.wall_seconds }} s
- Summe aller Phasen: {{ timings.cumulative_seconds }} s

Die Phasensumme liegt über der Gesamtdauer, weil Referenzen parallel geprüft werden.
`gate:`-Zeilen zählen Entscheidungen, die ohne LLM-Aufruf getroffen wurden.

| Phase | Anzahl | Summe (s) | längste (s) |
|---|--:|--:|--:|
{% for name, p in timings.phases.items() %}
| `{{ name }}` | {{ p.count }} | {{ p.seconds }} | {{ p.max_seconds }} |
{% endfor %}
{% endif %}
{% if errors %}

## Warnungen während des Laufs

{% for e in errors %}
- {{ e }}
{% endfor %}
{% endif %}

## Quellen im Detail
{% set sym_for = {"verified": "✓", "mismatch": "⚠", "not_found": "✗", "skipped": "–"} %}
{% for r in results %}

### {{ loop.index }}. {{ sym_for.get(r.status, "?") }} {{ r.reference.title or (r.reference.raw_text[:80] ~ "…") }}

- **Status:** {{ r.status }}
- **Workflow:** `{{ r.workflow_used }}`
- **Konfidenz:** {{ "%.2f"|format(r.confidence) }}
{% if r.reference.authors %}
- **Autoren:** {{ r.reference.authors | join("; ") }}
{% endif %}
{% if r.reference.year %}
- **Jahr:** {{ r.reference.year }}
{% endif %}
{% if r.reference.doi %}
- **DOI:** `{{ r.reference.doi }}`
{% endif %}
{% if r.reference.url %}
- **URL:** <{{ r.reference.url }}>
{% endif %}

**Begründung:** {{ r.reasoning or "—" }}

> {{ r.reference.raw_text }}
{% if r.discrepancies %}

**Abweichungen:**

{% for d in r.discrepancies %}
- {{ d }}
{% endfor %}
{% endif %}
{% if r.trace %}

**Ablauf:**

{% for step in r.trace %}
{{ loop.index }}. {{ step }}
{% endfor %}
{% endif %}
{% if r.found_metadata %}

<details><summary>Gefundene Metadaten</summary>

```json
{{ r.found_metadata | tojson(indent=2) }}
```

</details>
{% endif %}
{% endfor %}
