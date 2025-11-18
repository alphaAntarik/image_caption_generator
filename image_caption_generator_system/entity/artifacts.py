from dataclasses import dataclass

import pandas as pd


@dataclass
class DataIngestionArtifact:
    data:dict
@dataclass
class DataTransformationArtifact:
    df:pd.DataFrame
    max_len:int
    