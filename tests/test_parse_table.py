import asyncio

import pandas as pd

from utils.molecule_io import ColumnMapping, parse_table_with_mapping


def test_parse_table_returns_one_row_per_input():
    df = pd.DataFrame({
        "smi":  ["CCO", "",                                          ""],
        "ic":   ["",    "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",          ""],
        "ik":   ["",    "",                                          "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"],
    })
    m = ColumnMapping(smiles_col="smi", inchi_col="ic", inchikey_col="ik")
    rows = asyncio.run(parse_table_with_mapping(df, m))
    assert len(rows) == 3
    assert [r.source for r in rows] == ["smiles", "inchi", "inchikey"]
