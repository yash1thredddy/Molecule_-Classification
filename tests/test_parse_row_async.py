import pandas as pd
import pytest

from utils.molecule_io import ColumnMapping, parse_row_with_mapping_async


@pytest.mark.asyncio
async def test_async_parse_matches_sync_for_smiles():
    m = ColumnMapping(smiles_col="smi")
    r = pd.Series({"smi": "CCO"})
    pr = await parse_row_with_mapping_async(r, m)
    assert pr.source == "smiles"
    assert pr.smiles is not None
