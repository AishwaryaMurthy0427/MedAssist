"""Write notebooks/01_labels_eda.ipynb with empty outputs."""

import nbformat as nbf

cells = [
    (
        "md",
        "# Labels EDA\n\nQueries over `data/processed/medassist.duckdb` (built by `medassist.ingest.load`).",
    ),
    (
        "code",
        "import duckdb\n\ncon = duckdb.connect('../data/processed/medassist.duckdb', read_only=True)\nq = lambda sql: con.execute(sql).df()",
    ),
    ("md", "## Label counts by product type"),
    (
        "code",
        'q("""SELECT coalesce(nullif(product_type, \'\'), \'(no openfda)\') AS product_type, count(*) AS labels\nFROM labels GROUP BY 1 ORDER BY 2 DESC""")',
    ),
    ("md", "## Section presence rates"),
    (
        "code",
        'q("""SELECT section, count(DISTINCT set_id) AS labels,\n       round(100.0 * count(DISTINCT set_id) / (SELECT count(*) FROM labels), 1) AS pct\nFROM label_sections GROUP BY 1 ORDER BY 2 DESC LIMIT 25""")',
    ),
    ("md", "## Text length of the safety sections (characters)"),
    (
        "code",
        "q(\"\"\"SELECT section, count(*) AS n,\n       quantile_cont(length(text), 0.1) AS p10, quantile_cont(length(text), 0.5) AS p50,\n       quantile_cont(length(text), 0.9) AS p90\nFROM label_sections\nWHERE section IN ('boxed_warning', 'contraindications', 'drug_interactions', 'warnings')\nGROUP BY 1\"\"\")",
    ),
    ("md", "## Labels per ingredient set (labels that have an openfda generic name)"),
    (
        "code",
        'q("""SELECT n_labels, count(*) AS ingredient_sets FROM (\n  SELECT lower(generic_name) AS g, count(*) AS n_labels FROM labels WHERE generic_name <> \'\' GROUP BY 1)\nGROUP BY 1 ORDER BY 1 LIMIT 15""")',
    ),
    (
        "code",
        'q("""SELECT lower(generic_name) AS ingredient_set, count(*) AS labels FROM labels\nWHERE generic_name <> \'\' GROUP BY 1 ORDER BY 2 DESC LIMIT 10""")',
    ),
    ("md", "## Share of labels with a boxed warning"),
    (
        "code",
        'q("""SELECT count(DISTINCT s.set_id) AS with_boxed, (SELECT count(*) FROM labels) AS total,\n       round(100.0 * count(DISTINCT s.set_id) / (SELECT count(*) FROM labels), 1) AS pct\nFROM label_sections s WHERE s.section = \'boxed_warning\'""")',
    ),
    ("md", "## DDInter severity distribution"),
    ("code", 'q("SELECT level, count(*) AS pairs FROM ddi_pairs GROUP BY 1 ORDER BY 2 DESC")'),
]
nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in cells]
nbf.write(nb, "notebooks/01_labels_eda.ipynb")
