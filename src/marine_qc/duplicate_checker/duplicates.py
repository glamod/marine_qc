"""Common Data Model (CDM) pandas duplicate check."""

from __future__ import annotations
from itertools import chain
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from ..helpers.auxiliary import (
    SequenceAnyType,
    SequenceDatetimeType,
    SequenceIntType,
    SequenceNumberType,
    SequenceStrType,
    post_format_return_type,
)


__all__ = [
    "duplicate_check",
    "flag_duplicates",
    "get_duplicates",
    "remove_duplicates",
]


general_cll: dict[str, dict[str, Any]] = {
    "station_id": {"clevel": "ExactMatchLevel"},
    "lat": {"clevel": "AbsoluteDifferenceLevel", "threshold": 0.11},
    "lon": {"clevel": "AbsoluteDifferenceLevel", "threshold": 0.11},
    "vsi": {"clevel": "AbsoluteDifferenceLevel", "threshold": 0.09},
    "dsi": {"clevel": "AbsoluteDifferenceLevel", "threshold": 0.9},
    "date": {"clevel": "AbsoluteTimeDifferenceLevel", "threshold": 60},
}


class DupDetect:  # pylint: disable=too-many-instance-attributes
    """
    Class to detect, flag, and remove duplicate entries in a DataFrame using a comparison matrix from duckDB.

    Parameters
    ----------
    pairs : list of tuple of Any and Any
        Index pairs of potentially duplicated observations.
    groups : list of list of Any
        Groups of index pairs of potentially duplicated observations.
    settings : str
        SQL statement used for duplicate detection.
    data : pandas.DataFrame
        Original dataset.
    """

    def __init__(
        self,
        pairs: list[tuple[Any, Any]],
        groups: list[list[Any]],
        settings: str,
        data: pd.DataFrame,
    ) -> None:
        """
        Initialize a DupDetect instance.

        Parameters
        ----------
        pairs : list of tuple of Any and Any
            Index pairs of potentially duplicated observations.
        groups : list of list of Any
            Groups of index pairs of potentially duplicated observations.
        settings : dict
            Settings dict used for duplicate detection.
        data : pandas.DataFrame
            Original dataset.
        """
        self.pairs = pairs
        self.groups = groups
        self.settings = settings
        self.data = data.copy()
        self.keep = 0

        self.duplicates: pd.Series | None = None

    def get_duplicates(
        self,
        keep: str | int = "first",
        overwrite: bool = True,
    ) -> pd.Series:
        """
        Identify duplicate matches based on the comparison matrix.

        Parameters
        ----------
        keep : str or int, default: first
            Determines which duplicate entry should be retained.

            - ``"first"`` keeps the first occurrence.
            - ``"last"`` keeps the last occurrence.
            - Integer values keep the specified positional match.
        overwrite : bool, default: True
            Whether to recompute matches if already calculated.

        Returns
        -------
        pandas.Series
            A pandas Series containing the indexes of the corresponding duplicate(s).
        """
        if keep not in ["first", "last", -1, 0]:
            raise ValueError("keep has to be one of 'first', 'last', -1 or 0.")

        if keep == "first":
            keep = 0
        elif keep == "last":
            keep = -1

        if not overwrite and self.duplicates is not None:
            if self.keep != keep:
                raise ValueError("Previously calculated duplicates use a different keep setting. Set overwrite=True to recalculate.")
            return self.duplicates

        self.keep = keep  # type: ignore[assignment]

        duplicates = {}
        best_duplicates = []
        worst_duplicates = []

        for group in self.groups:
            group = list(group)

            if keep == -1:
                group = list(reversed(group))

            best = group[0]
            worst = group[1:]
            duplicates[best] = worst if len(worst) > 1 else worst[0]

            for idx in worst:
                duplicates[idx] = best

            best_duplicates.append(best)
            worst_duplicates.append(worst)

        self._best_duplicates = best_duplicates  # pylint: disable=attribute-defined-outside-init
        self._worst_duplicates = list(chain.from_iterable(worst_duplicates))  # pylint: disable=attribute-defined-outside-init

        self.duplicates = pd.Series(
            [duplicates.get(idx, np.nan) for idx in self.data.index],
            index=self.data.index,
            dtype=object,
            name="duplicates",
        )

        return self.duplicates

    def flag_duplicates(
        self,
        keep: str | int = "first",
    ) -> pd.Series:
        r"""
        Get result dataset with flagged duplicates.

        Parameters
        ----------
        keep : str or int, default: first
            Determines which duplicate entry should be retained.

            - ``"first"`` keeps the first occurrence.
            - ``"last"`` keeps the last occurrence.
            - Integer values keep the specified positional match.

        Returns
        -------
        pandas.Series
            Series containing duplicate flags for the detected observations.

        References
        ----------
        .. _duplicate_status: https://glamod.github.io/cdm-obs-documentation/tables/code_tables/duplicate_status/duplicate_status.html
        """
        self.get_duplicates(keep=keep, overwrite=False)

        flags = pd.Series(0, index=self.data.index, name="duplicate_flags")
        flags.loc[self._best_duplicates] = 1
        flags.loc[self._worst_duplicates] = 3
        return flags

    def remove_duplicates(
        self,
        keep: str | int = "first",
    ) -> pd.DataFrame:
        """
        Remove duplicate entries from the dataset.

        Parameters
        ----------
        keep : str or int
            Determines which duplicate entry should be retained.

            - ``"first"`` keeps the first occurrence.
            - ``"last"`` keeps the last occurrence.
            - Integer values keep the specified positional match.

        Returns
        -------
        tuple of pandas.Series
            A tuple of pandas Series containing all original input data with the duplicates removed.
        """
        self.get_duplicates(keep=keep, overwrite=False)

        return self.data.drop(index=self._worst_duplicates)


def reindex_nulls(df: pd.DataFrame, null_label: Any) -> pd.DataFrame:
    """
    Reindex a DataFrame in ascending order based on the number of 'null' strings in each row.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame. Cells with the string "null" are counted as nulls.
    null_label : Any
        Missing value representative.

    Returns
    -------
    pandas.DataFrame
        DataFrame reindexed so that rows with fewer 'null' values appear first.
        Original row order is preserved for rows with the same null count.
    """

    def is_missing(x: Any) -> bool:
        """
        Determine whether a value is considered missing.

        This function supports scalar values as well as nested iterables
        (lists, tuples, numpy arrays). A value is considered missing if it is:
        - NaN (as defined by ``pandas.isna``)
        - Equal to ``null_label``
        - Any element inside an iterable is missing (recursively checked)

        Parameters
        ----------
        x : Any
            Value to check for missingness.

        Returns
        -------
        bool
          True if the value (or any nested value) is missing, otherwise False.
        """
        if isinstance(x, (list, tuple, np.ndarray)):
            return any(is_missing(v) for v in x)

        if pd.isna(x):
            return True

        return bool(x == null_label)

    if df.empty:
        return df

    values = df.to_numpy(dtype=object)

    null_counts = np.zeros(len(df), dtype=np.int64)

    for i, row in enumerate(values):
        null_counts[i] = sum(is_missing(x) for x in row)

    order = np.argsort(null_counts, kind="stable")
    return df.iloc[order]


def build_dataframe(
    station_id: SequenceStrType,
    lat: SequenceNumberType,
    lon: SequenceNumberType,
    date: SequenceDatetimeType,
    vsi: SequenceNumberType,
    dsi: SequenceNumberType,
    extra: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Build a pandas DataFrame from the supplied columns.

    Parameters
    ----------
    station_id : :py:obj:`~marine_qc.SequenceStrType`, optional
        One-dimensional array of station IDs.
    lat : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional array of latitudes in degrees.
    lon : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional array of longitudes in degrees.
    date : :py:obj:`~marine_qc.SequenceDatetimeType`, optional
        One-dimensional array of datetime values.
    vsi : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional reported speed array in km/h.
    dsi : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional reported heading array in degrees.
    extra : dict, optional
        Additional column-value pairs.

    Returns
    -------
    pandas.DataFrame
        A pandas DataFrame from the supplied columns.
    """
    extra = extra or {}
    return pd.DataFrame(
        {
            "station_id": station_id,
            "lat": lat,
            "lon": lon,
            "date": date,
            "vsi": vsi,
            "dsi": dsi,
            **extra,
        }
    )


def prepare_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare a pandas DataFrame for detecting duplicates.

    Parameters
    ----------
    data : pandas.DataFrame
        A pandas DataFrame that should be prepared for detecting duplicates.

    Returns
    -------
    pandas.DataFrame
        A prepared pandas DataFrame for detecting duplicates.
    """
    data["unique_id"] = data.index

    for column, dtype in data.dtypes.items():
        if dtype == "str":
            data[column] = data[column].astype(object)

    return data


def prepare_nan_handling(nan_handling: str | list[str] | bool | None, columns: pd.Index) -> list[str]:
    """
    Resolve which DataFrame columns should be considered when handling NaN values or duplicate detection.

    Parameters
    ----------
    nan_handling : str, list of str, bool or None
        Specifies how NaN values are treated for duplicate detection on the
        selected columns.

        * ``True``  - treat **all** columns in ``columns`` as NaN-sensitive.
        * ``False`` - do not apply any NaN-handling (return an empty list).
        * ``None`` - do not apply any NaN-handling (return an empty list).
        * ``str``   - a single column name to which the NaN rule should be
          applied.
        * ``list[str]`` - an explicit list of column names to which the NaN
          rule should be applied.
    columns : pandas.Index
        The complete index of column names present in the DataFrame.

    Returns
    -------
    list of str
        A list of column names that should be used for NaN-aware duplicate
        comparison, based on the value of ``nan_handling``:

        * If ``nan_handling`` is ``True``, the function returns a list of **all**
          column names.
        * If ``nan_handling`` is a string, it returns a one-element list
          containing that column.
        * If ``nan_handling`` is an empty list, ``False`` or ``None``, it returns an empty
          list (no NaN handling).
        * If ``nan_handling`` is already a list of strings, it returns that list
          unchanged.
    """
    if nan_handling is True:
        return list(columns)
    if isinstance(nan_handling, str):
        return [nan_handling]
    if not nan_handling:
        return []
    return nan_handling


def make_comparison(
    column: str,
    compare_level_libraries: dict[str, Any],
    offsets: dict[str, float],
    ignore_entries: dict[str, Any],
    ignore_nan_both: list[str],
    ignore_nan_either: list[str],
) -> str | None:
    """
    Build a SQL condition for comparing two records in the specified column.

    Parameters
    ----------
    column : str
        Name of the data column.
    compare_level_libraries : dict
        Override comparison levels for selected columns.
        This modifies the comparison level used during comparison.
    offsets : dict
        Override comparison offsets for selected columns.
        This modifies the tolerance used during comparison.
    ignore_entries : dict
        Ignore specific values for selected columns during comparison.
    ignore_nan_both : list of str
        For selected columns, consider two observations as duplicates if both values being compared are NaN.
    ignore_nan_either : list of str
        For selected columns, consider two observations as duplicates if either value being compared is NaN.

    Returns
    -------
    str or None
        A SQL condition comparing the values of `column`.
    """

    def _get_offset() -> Any:  # numpydoc ignore=GL08
        if column in offsets:
            return offsets[column]

        if column in general_cll:
            return general_cll[column]["threshold"]

        raise ValueError(f"No offset or absolute-difference configuration found for column '{column}'.")

    if column in compare_level_libraries:
        clevel = compare_level_libraries[column]
    elif column in general_cll:
        clevel = general_cll[column]["clevel"]
    else:
        return None

    if clevel == "ExactMatchLevel":
        comparison = [f"l.{column} = r.{column}"]
    elif clevel == "AbsoluteDifferenceLevel":
        offset = _get_offset()
        comparison = [f"r.{column} BETWEEN l.{column} - {offset} AND l.{column} + {offset}"]
    elif clevel == "AbsoluteTimeDifferenceLevel":
        offset = _get_offset()
        comparison = [f"r.{column} BETWEEN l.{column} - INTERVAL '{offset} seconds' AND l.{column} + INTERVAL '{offset} seconds'"]
    else:
        raise ValueError(
            f"Unknown matching level: '{clevel}'. Use one of 'ExactMatchLevel', 'AbsoluteDifferenceLevel', 'AbsoluteTimeDifferenceLevel'."
        )

    if column in ignore_entries:
        entries = ignore_entries[column]
        entries = entries if isinstance(entries, list) else [entries]

        values = ", ".join(f"'{entry}'" for entry in entries)
        comparison.append(f"l.{column} IN ({values}) OR r.{column} IN ({values})")

    if column in ignore_nan_either:
        comparison.append(f"l.{column} IS NULL OR r.{column} IS NULL")
    if column in ignore_nan_both:
        comparison.append(f"l.{column} IS NULL AND r.{column} IS NULL")

    if len(comparison) == 1:
        return comparison[0]

    return f"({' OR '.join(f'({comp})' for comp in comparison)})"


def group_matches(pairs: list[tuple[Any, Any]], order_map: dict[Any, Any]) -> list[list[Any]]:
    """
    Re-order and group matched entity pairs according to a supplied ordering.

    Parameters
    ----------
    pairs : list of tuples
        A list of duplicate pairs.
    order_map : dict[Any, Any]
        Mapping from an identifier to a sortable rank (e.g. integer).  The
        function uses this map to:

        * decide whether to swap the left/right columns so that the left side
          always has the smaller rank,
        * sort the matches first by the left-hand rank and then by the
          right-hand rank.

    Returns
    -------
    groups: list[list[Any]]
        A list of groups, where each group is a list of identifiers that are
        transitively connected through the matches. For example, if the input
        contains pairs `(A, B)` and `(B, C)`, the result will contain a
        single group `[A, B, C]`. Unconnected pairs appear as separate
        two-element groups.
    pairs: list[tuple[Any, Any]]
        Corresponding pairs to `groups`.
    """

    def find(x: Any) -> Any:  # numpydoc ignore=GL08
        if x not in parent:
            parent[x] = x
            rank[x] = 0

        root = x
        while parent[root] != root:
            root = parent[root]

        while parent[x] != x:
            next_x = parent[x]
            parent[x] = root
            x = next_x

        return root

    def union(a: Any, b: Any) -> None:  # numpydoc ignore=GL08
        root_a = find(a)
        root_b = find(b)

        if root_a == root_b:
            return

        rank_a = rank[root_a]
        rank_b = rank[root_b]

        if rank_a < rank_b:
            root_a, root_b = root_b, root_a
        elif rank_a == rank_b:
            rank[root_a] += 1

        parent[root_b] = root_a

    parent: dict[Any, Any] = {}
    rank: dict[Any, int] = {}

    for a, b in pairs:
        union(a, b)

    ordered = sorted(parent, key=order_map.__getitem__)

    components: dict[Any, list[Any]] = {}

    for uid in ordered:
        root = find(uid)
        components.setdefault(root, []).append(uid)

    return list(components.values())


def duplicate_check(
    station_id: SequenceStrType | None = None,
    lat: SequenceNumberType | None = None,
    lon: SequenceNumberType | None = None,
    date: SequenceDatetimeType | None = None,
    vsi: SequenceNumberType | None = None,
    dsi: SequenceNumberType | None = None,
    data: pd.DataFrame | None = None,
    blocking_columns: str | list[str] | None = None,
    ignore_columns: str | list[str] | None = None,
    ignore_entries: dict[str, list[Any]] | None = None,
    ignore_nan_both: str | list[str] | bool = True,
    ignore_nan_either: str | list[str] | bool | None = None,
    offsets: dict[str, Any] | None = None,
    compare_level_libraries: dict[str, Any] | None = None,
    reindex_by_null: bool = True,
    null_label: Any = "null",
    **kwargs: dict[str, Any],
) -> DupDetect:
    r"""
    Detect potentially duplicated observations using `Python SPLINK Toolkit <https://moj-analytical-services.github.io/splink/index.html>`_.

    This function builds a pandas DataFrame from the provided observation metadata and compares records using configurable
    record linkage rules.

    Candidate record pairs are generated using the SPLINK framework, after which only pairs satisfying
    all configured comparison conditions are retained as duplicates.

    The result is returned as a :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect` object
    containing the processed input data, detected duplicate groups, and comparison configuration information.

    Parameters
    ----------
    station_id : :py:obj:`~marine_qc.SequenceStrType`, optional
        One-dimensional array of station IDs.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``data`` is provided.
    lat : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional array of latitudes in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``data`` is provided.
    lon : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional array of longitudes in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``data`` is provided.
    date : :py:obj:`~marine_qc.SequenceDatetimeType`, optional
        One-dimensional array of datetime values.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``data`` is provided.
    vsi : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional reported speed array in km/h.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``data`` is provided.
    dsi : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional reported heading array in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``data`` is provided.
    data : pandas.DataFrame, optional
        A pandas DataFrame containing the relevant input data.
        If provided, all input data arguments (``station_id``, ``lat``, ``lon``, ``date``, ``vsi`` and ``dsi``)
        are ignored.
    blocking_columns : str or list of str, optional
        Columns used to generate candidate pairs during the blocking stage.
        If an empty list is provided, all possible record pairs are generated as candidates before comparison.
        Defaults to: ["station_id", "lat", "lon", "date"].
    ignore_columns : str or list, optional
        Column names to exclude entirely from duplicate detection.
        For rows containing ignored values, the corresponding comparison is treated as a match for that column.
    ignore_entries : dict, optional
        Ignore specific values for selected columns during comparison.

        This is useful when placeholder or invalid values should not prevent duplicate matches.

        Keys correspond to column names and values correspond to entries to ignore.
        Values have to be lists.

        Ignore missing station IDs::

            ignore_entries = {
                "station_id": ["UNKNOWN"],
            }

        Ignore multiple values::

            ignore_entries = {
                "station_id": ["UNKNOWN", "MISSING"],
            }
    ignore_nan_both : str, list of str or bool, default: True
        For selected columns, consider two observations as duplicates whenever both compared value are NaN.
        If True, all columns are affected.
    ignore_nan_either : str, list of str or bool, optional
        For selected columns, consider two observations as duplicates whenever either compared value is NaN.
        If True, all columns are affected.
    offsets : dict, optional
        Override comparison offsets for selected columns.
        This modifies the tolerance used during comparison.

        Example::

            offsets = {
                "lat": 0.05,
                "lon": 0.05,
            }
    compare_level_libraries : dict, optional
        Override comparison levels for selected columns.
        This modifies the comparison level used during comparison.

        Example::

            compare_level_libraries = {
                "lat: "ExactMatchLevel",
            }
    reindex_by_null : bool, optional
        If True, rows are reordered according to the number of missing values.
        Rows may be reordered based on the distribution of missing values.
        This can improve duplicate matching performance and consistency when null values are present.
    null_label : str, optional
        Placeholder value used internally when ``reindex_by_null=True``.
    \**kwargs : dict
        Additional columns to include in duplicate detection.

        Extra keyword arguments are added directly to the internal DataFrame.

        Example::

           duplicate_check(
               station_id,
               lat,
               lon,
               date,
               vsi,
               dsi,
               platform_type=platform_type,
               source=source,
           )

    Returns
    -------
    :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect`
        Duplicate detection result object.

        The returned object contains:

        - The processed input data.
        - Detected duplicate groups.
        - Comparison configuration information.

    Warnings
    --------
    If `ignore_nan_either` is set, this can lead to misleading duplicate chains.

    In this example, we focus on only two input variables:

    >>> df = pd.DataFrame(
    ...     {
    ...         "station_id": ["A", "A", "A", "A", "A"],
    ...         "lon": [29.7, -29.7, 29.7, np.nan, 29.7],
    ...         "lat": [32.6, 32.6, -32.6, 32.6, None],
    ...     }
    ... )
    >>> df
      station_id   lon   lat
    0          A  29.7  32.6
    1          A -29.7  32.6
    2          A  29.7 -32.6
    3          A   NaN  32.6
    4          A  29.7   NaN

    This produces the following duplicate pairs:

    >>> detected = duplicate_check(data=df, ignore_nan_either=True)
    >>> detected.pairs
    [(0, 3), (0, 4), (1, 3), (2, 4), (3, 4)]

    * (0,3): (["A", 29.7  ], ["A" , np.nan])
    * (0,4): (["A", 29.7  ], [None, 29.7])
    * (1,3): (["A", -29.7 ], ["A" , np.nan])
    * (2,4): (["B", 29.7  ], [None, 29.7])
    * (3,4): (["A", np.nan], [None, 29.7])

    All of these duplicates pairs are reasonable if two observations are considered as duplicates whenever either compared value is NaN.

    However, this also produces the following misleading duplicate chains, even though the connected observations are clearly not duplicates:

    * 0 -> 3 -> 1
    * 0 -> 4 -> 2

    Since (3,4) is also considered a duplicate pair, all entries are connected, resulting in:

    >>> detected.groups
    [[0, 3, 4, 1, 2]]

    Examples
    --------
    Basic usage:

    >>> station_id = ["S1", "S1", "S1", "S1", "UNKNOWN"]
    >>> lat = [51.0, 51.0, 51.1, 51.1, 51.0]
    >>> lon = [0.1, 0.3, 0.2, 0.3, 0.1]
    >>> date = pd.to_datetime(["2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00"])
    >>> vsi = [10.0, 8.0, 10.0, 8.0, 10.0]
    >>> dsi = [90, 90, 90, 90, 90]
    >>> dup = duplicate_check(
    ...     station_id=station_id,
    ...     lat=lat,
    ...     lon=lon,
    ...     date=date,
    ...     vsi=vsi,
    ...     dsi=dsi,
    ... )
    >>> dup.pairs
    [(0, 2), (1, 3)]

    Using additional observations:

    >>> temperature = [25.3, 25.3, 25.3, 26.3, 25.3]
    >>> dup = duplicate_check(
    ...     station_id=station_id,
    ...     lat=lat,
    ...     lon=lon,
    ...     date=date,
    ...     vsi=vsi,
    ...     dsi=dsi,
    ...     temperature=temperature,
    ...     compare_level_libraries={"temperature": "AbsoluteDifferenceLevel"},
    ...     offsets={"temperature": 0.5},
    ... )
    >>> dup.pairs
    [(0, 2)]

    For more information about the Compare Level Libraries see the SPLINK documentation:
    https://moj-analytical-services.github.io/splink/api_docs/comparison_level_library.html

    Ignoring placeholder station IDs:

    >>> dup = duplicate_check(
    ...     station_id=station_id,
    ...     lat=lat,
    ...     lon=lon,
    ...     date=date,
    ...     vsi=vsi,
    ...     dsi=dsi,
    ...     ignore_entries={"station_id": ["UNKNOWN"]},
    ... )
    >>> dup.pairs
    [(0, 2), (0, 4), (1, 3), (2, 4)]

    Increasing spatial tolerances:

    >>> dup = duplicate_check(
    ...     station_id=station_id,
    ...     lat=lat,
    ...     lon=lon,
    ...     date=date,
    ...     vsi=vsi,
    ...     dsi=dsi,
    ...     offsets={"lat": 0.1},
    ... )
    >>> dup.pairs
    []
    """
    if data is None:
        if station_id is None or lat is None or lon is None or date is None or vsi is None or dsi is None:
            raise ValueError("Parameters 'station_id', 'lat', 'lon', 'date', 'vsi' and 'dsi' must be provided if 'data' is None.")
        data = build_dataframe(station_id, lat, lon, date, vsi, dsi, kwargs)

    if not data.index.is_unique:
        raise ValueError("DataFrame index must be unique for duplicate detection.")

    data_orig = data.copy(deep=True)
    data = data.copy(deep=True)

    if reindex_by_null is True:
        data = reindex_nulls(data, null_label=null_label)

    data = prepare_dataframe(data)

    columns = data.columns

    if blocking_columns is None:
        blocking_columns = ["station_id", "lat", "lon", "date"]
    blocking_columns = blocking_columns if isinstance(blocking_columns, str) else blocking_columns

    ignore_entries = ignore_entries or {}
    ignore_columns = ignore_columns or []
    ignore_columns = ignore_columns if isinstance(ignore_columns, str) else ignore_columns

    ignore_nan_both = prepare_nan_handling(ignore_nan_both, columns)
    ignore_nan_either = prepare_nan_handling(ignore_nan_either, columns)

    offsets = offsets or {}
    compare_level_libraries = compare_level_libraries or {}

    blocking_rules = []
    comparison_rules = []

    for column in columns:
        if column in ignore_columns:
            continue

        comparison = make_comparison(
            column,
            compare_level_libraries,
            offsets,
            ignore_entries,
            ignore_nan_both,
            ignore_nan_either,
        )

        if comparison is None:
            continue

        if column in blocking_columns:
            blocking_rules.append(comparison)
        else:
            comparison_rules.append(comparison)

    blocking_conditions = " AND ".join(blocking_rules) if blocking_rules else "TRUE"

    blocking_query = f"""
      CREATE TEMP TABLE candidate_pairs AS
      SELECT
        l.unique_id AS unique_id_l,
        r.unique_id AS unique_id_r
      FROM records l
      JOIN records r
        ON l.unique_id < r.unique_id
        AND {blocking_conditions}
    """  # noqa: S608

    comparison_conditions = " AND ".join(comparison_rules)

    comparison_query = f"""
      SELECT
        c.unique_id_l,
        c.unique_id_r
      FROM candidate_pairs c
      JOIN records l ON l.unique_id = c.unique_id_l
      JOIN records r ON r.unique_id = c.unique_id_r
      {"WHERE " + comparison_conditions if comparison_rules else ""}
    """  # noqa: S608

    with duckdb.connect() as con:
        con.register("records", data)
        con.execute(blocking_query)
        pairs = con.execute(comparison_query).fetchall()

    order_map = {uid: i for i, uid in enumerate(data.index)}
    groups = group_matches(pairs, order_map)

    settings = f"{blocking_query}\n\n{comparison_query}"

    return DupDetect(pairs, groups, settings, data_orig)


@post_format_return_type("station_id", "lat", "lon", "date", "vsi", "dsi", "data", "detected", multiple=True, dtype=None, keep_index=True)
def remove_duplicates(
    station_id: SequenceStrType | None = None,
    lat: SequenceNumberType | None = None,
    lon: SequenceNumberType | None = None,
    date: SequenceDatetimeType | None = None,
    vsi: SequenceNumberType | None = None,
    dsi: SequenceNumberType | None = None,
    data: pd.DataFrame | None = None,
    detected: DupDetect | None = None,
    keep: str | int = "first",
    **kwargs: Any,
) -> (
    tuple[
        SequenceStrType,
        SequenceNumberType,
        SequenceNumberType,
        SequenceDatetimeType,
        SequenceNumberType,
        SequenceNumberType,
        *tuple[SequenceAnyType, ...],
    ]
    | pd.DataFrame
):
    r"""
    Remove potentially duplicated observations using `Python SPLINK Toolkit <https://moj-analytical-services.github.io/splink/index.html>`_.

    This function identifies duplicate observations either from a precomputed
    :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect` instance or by internally calling
    :py:func:`~marine_qc.duplicate_checker.duplicates.duplicate_check`.

    Candidate record pairs are generated using the SPLINK framework, after which only pairs satisfying
    all configured comparison conditions are retained as duplicates.

    The function removes duplicate observations according to the selected ``keep`` strategy and returns the filtered input data.

    Parameters
    ----------
    station_id : :py:obj:`~marine_qc.SequenceStrType`, optional
        One-dimensional array of station IDs.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    lat : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional array of latitudes in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    lon : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional array of longitudes in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    date : :py:obj:`~marine_qc.SequenceDatetimeType`, optional
        One-dimensional array of datetime values.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    vsi : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional reported speed array in km/h.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    dsi : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional reported heading array in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    data : pandas.DataFrame, optional
        A pandas.DataFrame containing the relevant input data.
        Ignored if ``detected`` is provided.
        If provided, all input data arguments (``station_id``, ``lat``, ``lon``, ``date``, ``vsi`` and ``dsi``)
        are ignored.
    detected : :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect`, optional
        A :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect` instance that already contains
        detected duplicates to flag.
        If provided, duplicate detection is not rerun and all input data arguments
        (``station_id``, ``lat``, ``lon``, ``date``, ``vsi``, ``dsi``, and ``data``) are ignored.
    keep : str or int, default: first
        Determines which duplicate entry should be retained.

        - ``"first"`` keeps the first occurrence.
        - ``"last"`` keeps the last occurrence.
        - Integer values keep the specified positional match.
    \**kwargs : Any
        Additional keyword arguments passed to :py:func:`~marine_qc.duplicate_checker.duplicates.duplicate_check`
        when ``detected`` is not provided.
        Additionally, that could be extra input data as well.

    Returns
    -------
    tuple of result arrays or pd.DataFrame.
        Same type as input
        A tuple of all input data without the removed duplicated rows
        or a pandas.DataFrame if ``data`` is provided.

    Raises
    ------
    ValueError
        If none of ``detected``, ``data``, ``station_id``, ``lat``, ``lon``, ``date``, ``vsi`` and ``dsi`` is set.

    Notes
    -----
    If ``detected`` is set, ``station_id``, ``lat``, ``lon``, ``date``, ``vsi``, ``dsi`` and ``data`` are ignored.
    If ``detected`` is set, the function always returns pandas.Series.
    If ``data`` is set, ``station_id``, ``lat``, ``lon``, ``date``, ``vsi`` and ``dsi`` are ignored.

    Examples
    --------
    Remove duplicates directly from raw observations:

    >>> station_id = ["S1", "S1", "S1", "S1", "UNKNOWN"]
    >>> lat = [51.0, 51.0, 51.1, 51.1, 51.0]
    >>> lon = [0.1, 0.3, 0.2, 0.3, 0.1]
    >>> date = pd.to_datetime(["2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00"])
    >>> vsi = [10.0, 8.0, 10.0, 8.0, 10.0]
    >>> dsi = [90, 90, 90, 90, 90]
    >>> results = remove_duplicates(
    ...     station_id=station_id,
    ...     lat=lat,
    ...     lon=lon,
    ...     date=date,
    ...     vsi=vsi,
    ...     dsi=dsi,
    ... )
    >>> results[0]
    ['S1', 'S1', 'UNKNOWN']
    >>> results[1]
    [51.0, 51.0, 51.0]
    >>> results[2]
    [0.1, 0.3, 0.1]
    >>> results[3]
    [Timestamp('2023-01-01 00:00:00'), Timestamp('2023-01-01 03:00:00'), Timestamp('2023-01-01 00:00:00')]
    >>> results[4]
    [10.0, 8.0, 10.0]
    >>> results[5]
    [90, 90, 90]

    Use a precomputed duplicate detection result which always returns a tuple of pandas Series:

    >>> station_id = ["S1", "S1", "S1", "S1", "UNKNOWN"]
    >>> lat = [51.0, 51.0, 51.1, 51.1, 51.0]
    >>> lon = [0.1, 0.3, 0.2, 0.3, 0.1]
    >>> date = pd.to_datetime(["2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00"])
    >>> vsi = [10.0, 8.0, 10.0, 8.0, 10.0]
    >>> dsi = [90, 90, 90, 90, 90]
    >>> detected = duplicate_check(
    ...     station_id=station_id,
    ...     lat=lat,
    ...     lon=lon,
    ...     date=date,
    ...     vsi=vsi,
    ...     dsi=dsi,
    ... )
    >>> results = remove_duplicates(detected=detected)
    >>> results[0]
    0         S1
    1         S1
    4    UNKNOWN
    Name: station_id, dtype: str
    >>> results[1]
    0    51.0
    1    51.0
    4    51.0
    Name: lat, dtype: float64
    >>> results[2]
    0    0.1
    1    0.3
    4    0.1
    Name: lon, dtype: float64
    >>> results[3]
    0   2023-01-01 00:00:00
    1   2023-01-01 03:00:00
    4   2023-01-01 00:00:00
    Name: date, dtype: datetime64[us]
    >>> results[4]
    0    10.0
    1     8.0
    4    10.0
    Name: vsi, dtype: float64
    >>> results[5]
    0    90
    1    90
    4    90
    Name: dsi, dtype: int64
    """
    if all(x is None for x in (detected, station_id, lat, lon, date, vsi, dsi, data)):
        raise ValueError(
            "None of `detected`, `station_id`, `lat`, `lon`, `date`, `vsi`, `dsi` and `data` is set."
            "Set `dupdetect` or `data` or at least one of `station_id`, `lat`, `lon`, `date`, `vsi` and `dsi`."
        )

    if detected is None:
        detected = duplicate_check(station_id, lat, lon, date, vsi, dsi, data, **kwargs)

    result = detected.remove_duplicates(keep=keep)

    if isinstance(data, pd.DataFrame):
        return result

    return tuple(result[col] for col in result.columns)


@post_format_return_type("station_id", "lat", "lon", "date", "vsi", "dsi", "data", "detected")
def flag_duplicates(
    station_id: SequenceStrType | None = None,
    lat: SequenceNumberType | None = None,
    lon: SequenceNumberType | None = None,
    date: SequenceDatetimeType | None = None,
    vsi: SequenceNumberType | None = None,
    dsi: SequenceNumberType | None = None,
    data: pd.DataFrame | None = None,
    detected: DupDetect | None = None,
    keep: str | int = "first",
    **kwargs: Any,
) -> SequenceIntType:
    r"""
    Flag potentially duplicated observations using `Python SPLINK Toolkit <https://moj-analytical-services.github.io/splink/index.html>`_.

    This function identifies duplicate observations either from a precomputed
    :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect` instance or by internally calling
    :py:func:`~marine_qc.duplicate_checker.duplicates.duplicate_check`.

    Candidate record pairs are generated using the SPLINK framework, after which only pairs satisfying
    all configured comparison conditions are retained as duplicates.

    The function returns duplicate flags for the detected observations according to the selected ``keep`` strategy.

    Parameters
    ----------
    station_id : :py:obj:`~marine_qc.SequenceStrType`, optional
        One-dimensional array of station IDs.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    lat : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional array of latitudes in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    lon : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional array of longitudes in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    date : :py:obj:`~marine_qc.SequenceDatetimeType`, optional
        One-dimensional array of datetime values.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    vsi : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional reported speed array in km/h.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    dsi : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional reported heading array in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    data : pandas.DataFrame, optional
        A pandas.DataFrame containing the relevant input data.
        Ignored if ``detected`` is provided.
        If provided, all input data arguments (``station_id``, ``lat``, ``lon``, ``date``, ``vsi`` and ``dsi``)
        are ignored.
    detected : :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect`, optional
        A :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect` instance that already contains
        detected duplicates to flag.
        If provided, duplicate detection is not rerun and all input data arguments
        (``station_id``, ``lat``, ``lon``, ``date``, ``vsi``, ``dsi``, and ``data``) are ignored.
    keep : str or int, default: first
        Determines which duplicate entry should be retained.

        - ``"first"`` keeps the first occurrence.
        - ``"last"`` keeps the last occurrence.
        - Integer values keep the specified positional match.
    \**kwargs : Any
        Additional keyword arguments passed to :py:func:`~marine_qc.duplicate_checker.duplicates.duplicate_check`
        when ``detected`` is not provided.
        Additionally, that could be extra input data as well.

    Returns
    -------
    :py:obj:`~marine_qc.SequenceIntType`
        Same type as input, but with integer values

          - Returns 0 (or array/sequence/Series of 1s) for unique observation(s)
          - Returns 1 (or array/sequence/Series of 1s) for best duplicate(s)
          - Returns 3 (or array/sequence/Series of 1s) for worst duplicate(s)

    Raises
    ------
    ValueError
        If none of ``detected``, ``data``, ``station_id``, ``lat``, ``lon``, ``date``, ``vsi`` and ``dsi`` is set.

    Notes
    -----
    If ``detected`` is set, ``station_id``, ``lat``, ``lon``, ``date``, ``vsi``, ``dsi`` and ``data`` are ignored.
    If ``detected`` is set, the function always returns pandas.Series.
    If ``data`` is set, ``station_id``, ``lat``, ``lon``, ``date``, ``vsi`` and ``dsi`` are ignored.

    Examples
    --------
    Flag duplicates directly from raw observations:

    >>> station_id = ["S1", "S1", "S1", "S1", "UNKNOWN"]
    >>> lat = [51.0, 51.0, 51.1, 51.1, 51.0]
    >>> lon = [0.1, 0.3, 0.2, 0.3, 0.1]
    >>> date = pd.to_datetime(["2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00"])
    >>> vsi = [10.0, 8.0, 10.0, 8.0, 10.0]
    >>> dsi = [90, 90, 90, 90, 90]
    >>> flags = flag_duplicates(
    ...     station_id=station_id,
    ...     lat=lat,
    ...     lon=lon,
    ...     date=date,
    ...     vsi=vsi,
    ...     dsi=dsi,
    ... )
    >>> flags
    [1, 1, 3, 3, 0]

    Use a precomputed duplicate detection result which always returns a pandas Series:

    >>> station_id = ["S1", "S1", "S1", "S1", "UNKNOWN"]
    >>> lat = [51.0, 51.0, 51.1, 51.1, 51.0]
    >>> lon = [0.1, 0.3, 0.2, 0.3, 0.1]
    >>> date = pd.to_datetime(["2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00"])
    >>> vsi = [10.0, 8.0, 10.0, 8.0, 10.0]
    >>> dsi = [90, 90, 90, 90, 90]
    >>> detected = duplicate_check(
    ...     station_id=station_id,
    ...     lat=lat,
    ...     lon=lon,
    ...     date=date,
    ...     vsi=vsi,
    ...     dsi=dsi,
    ... )
    >>> flags = flag_duplicates(detected=detected)
    >>> flags
    0    1
    1    1
    2    3
    3    3
    4    0
    Name: duplicate_flags, dtype: int64
    """
    if all(x is None for x in (detected, station_id, lat, lon, date, vsi, dsi, data)):
        raise ValueError(
            "None of `detected`, `station_id`, `lat`, `lon`, `date`, `vsi`, `dsi` and `data` is set."
            "Set `dupdetect` or `data` or at least one of `station_id`, `lat`, `lon`, `date`, `vsi` and `dsi`."
        )

    if detected is None:
        detected = duplicate_check(station_id, lat, lon, date, vsi, dsi, data, **kwargs)

    return detected.flag_duplicates(keep=keep)


@post_format_return_type("station_id", "lat", "lon", "date", "vsi", "dsi", "data", "detected")
def get_duplicates(
    station_id: SequenceStrType | None = None,
    lat: SequenceNumberType | None = None,
    lon: SequenceNumberType | None = None,
    date: SequenceDatetimeType | None = None,
    vsi: SequenceNumberType | None = None,
    dsi: SequenceNumberType | None = None,
    data: pd.DataFrame | None = None,
    detected: DupDetect | None = None,
    keep: str | int = "first",
    **kwargs: Any,
) -> SequenceAnyType:
    r"""
    Get potentially duplicated observations using `Python SPLINK Toolkit <https://moj-analytical-services.github.io/splink/index.html>`_.

    This function identifies duplicate observations either from a precomputed
    :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect` instance or by internally calling
    :py:func:`~marine_qc.duplicate_checker.duplicates.duplicate_check`.

    Candidate record pairs are generated using the SPLINK framework, after which only pairs satisfying
    all configured comparison conditions are retained as duplicates.

    The function returns the indices of the detected duplicate observations according to the selected ``keep`` strategy.

    Parameters
    ----------
    station_id : :py:obj:`~marine_qc.SequenceStrType`, optional
        One-dimensional array of station IDs.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    lat : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional array of latitudes in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    lon : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional array of longitudes in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    date : :py:obj:`~marine_qc.SequenceDatetimeType`, optional
        One-dimensional array of datetime values.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    vsi : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional reported speed array in km/h.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    dsi : :py:obj:`~marine_qc.SequenceNumberType`, optional
        One-dimensional reported heading array in degrees.
        Can be a sequence (e.g., list or tuple), a one-dimensional NumPy array, or a pandas Series.
        Ignored if ``detected`` or ``data`` is provided.
    data : pandas.DataFrame, optional
        A pandas.DataFrame containing the relevant input data.
        Ignored if ``detected`` is provided.
        If provided, all input data arguments (``station_id``, ``lat``, ``lon``, ``date``, ``vsi`` and ``dsi``)
        are ignored.
    detected : :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect`, optional
        A :py:class:`~marine_qc.duplicate_checker.duplicates.DupDetect` instance that already contains
        detected duplicates to flag.
        If provided, duplicate detection is not rerun and all input data arguments
        (``station_id``, ``lat``, ``lon``, ``date``, ``vsi``, ``dsi``, and ``data``) are ignored.
    keep : str or int, default: first
        Determines which duplicate entry should be retained.

        - ``"first"`` keeps the first occurrence.
        - ``"last"`` keeps the last occurrence.
        - Integer values keep the specified positional match.
    \**kwargs : Any
        Additional keyword arguments passed to :py:func:`~marine_qc.duplicate_checker.duplicates.duplicate_check`
        when ``detected`` is not provided.
        Additionally, that could be extra input data as well.

    Returns
    -------
    :py:obj:`~marine_qc.SequenceValueType`
        Same type as input, but with indexes' type values

          Returns the indexes of the corresponding duplicate(s).

    Raises
    ------
    ValueError
        If none of ``detected``, ``data``, ``station_id``, ``lat``, ``lon``, ``date``, ``vsi`` and ``dsi`` is set.

    Notes
    -----
    If ``detected`` is set, ``station_id``, ``lat``, ``lon``, ``date``, ``vsi``, ``dsi`` and ``data`` are ignored.
    If ``detected`` is set, the function always returns pandas.Series.
    If ``data`` is set, ``station_id``, ``lat``, ``lon``, ``date``, ``vsi`` and ``dsi`` are ignored.

    Examples
    --------
    Get duplicates directly from raw observations:

    >>> station_id = ["S1", "S1", "S1", "S1", "UNKNOWN"]
    >>> lat = [51.0, 51.0, 51.1, 51.1, 51.0]
    >>> lon = [0.1, 0.3, 0.2, 0.3, 0.1]
    >>> date = pd.to_datetime(["2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00"])
    >>> vsi = [10.0, 8.0, 10.0, 8.0, 10.0]
    >>> dsi = [90, 90, 90, 90, 90]
    >>> duplicates = get_duplicates(
    ...     station_id=station_id,
    ...     lat=lat,
    ...     lon=lon,
    ...     date=date,
    ...     vsi=vsi,
    ...     dsi=dsi,
    ... )
    >>> duplicates
    [2, 3, 0, 1, nan]

    Use a precomputed duplicate detection result which always returns a pandas Series:

    >>> station_id = ["S1", "S1", "S1", "S1", "UNKNOWN"]
    >>> lat = [51.0, 51.0, 51.1, 51.1, 51.0]
    >>> lon = [0.1, 0.3, 0.2, 0.3, 0.1]
    >>> date = pd.to_datetime(["2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00", "2023-01-01 03:00", "2023-01-01 00:00"])
    >>> vsi = [10.0, 8.0, 10.0, 8.0, 10.0]
    >>> dsi = [90, 90, 90, 90, 90]
    >>> detected = duplicate_check(
    ...     station_id=station_id,
    ...     lat=lat,
    ...     lon=lon,
    ...     date=date,
    ...     vsi=vsi,
    ...     dsi=dsi,
    ... )
    >>> duplicates = get_duplicates(detected=detected)
    >>> duplicates
    0      2
    1      3
    2      0
    3      1
    4    NaN
    Name: duplicates, dtype: object
    """
    if all(x is None for x in (detected, station_id, lat, lon, date, vsi, dsi, data)):
        raise ValueError(
            "None of `detected`, `station_id`, `lat`, `lon`, `date`, `vsi`, `dsi` and `data` is set."
            "Set `dupdetect` or `data` or at least one of `station_id`, `lat`, `lon`, `date`, `vsi` and `dsi`."
        )

    if detected is None:
        detected = duplicate_check(station_id, lat, lon, date, vsi, dsi, data, **kwargs)

    return detected.get_duplicates(keep=keep)
