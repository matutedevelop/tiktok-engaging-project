import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import pandas as pd
    import numpy as np
    from pathlib import Path
    import typer


@app.cell
def _():
    mo.md("""
    # Preparación del dataset
    """)
    return


@app.cell
def _():
    DROP_COLUMNS = [
        "stitch_display",
        "duet_display",
        "city",
        "poi_tt_type_name_super",
        "poi_tt_type_code",
        "country_code",
        "item_control_can_repost",
        "official_item",
        "original_item",
        "share_enabled",
    ]

    BOOLEAN_FEATURES = [
        "duet_enabled",
        "is_ad",
        "item_mute",
        "stitch_enabled",
        "music_original",
    ]
    NOMINAL_FEATURES = [
        "desc",
        "address",
        "poi_name",
        "city_code",
        "poi_category",
        "poi_tt_type_name_medium",
        "poi_tt_type_name_tiny",
        "challenges",
        "music_id",
        "music_title",
        "duet_info_duet_from_id",
        "music_author_name",
        "poi_id",
        "diversification_id",
        "item_comment_status",
    ]
    NUMERICAL_FEATURES = [
        "music_duration",
        "vq_score",
        "duration",
    ]
    TARGET = "play_count"

    ID_FEATURES = [c for c in NOMINAL_FEATURES if c.endswith("id")]
    KEEP_COLUMNS = (
        BOOLEAN_FEATURES + NOMINAL_FEATURES + NUMERICAL_FEATURES + [TARGET]
    )

    ROOT = Path(__file__).parent.parent
    return (
        BOOLEAN_FEATURES,
        DROP_COLUMNS,
        ID_FEATURES,
        KEEP_COLUMNS,
        NOMINAL_FEATURES,
        NUMERICAL_FEATURES,
        ROOT,
        TARGET,
    )


@app.cell
def _(ROOT):
    df_raw = pd.read_parquet(ROOT / "data" / "raw" / "sample_data.parquet")
    return (df_raw,)


@app.cell
def _():
    mo.md("""
    ## 1. Selección de variables
    """)
    return


@app.cell
def _(DROP_COLUMNS, KEEP_COLUMNS, df_raw):
    def drop_columns(df: pd.DataFrame) -> pd.DataFrame:
        _df = df.copy(deep=True)
        _df = _df.drop(
            columns=[c for c in DROP_COLUMNS if c in df_raw.columns]
        )
        faltantes = [c for c in KEEP_COLUMNS if c not in _df.columns]
        if faltantes:
            raise KeyError(
                f"Columnas esperadas que no están en el dataset: {faltantes}"
            )
        _df = _df[KEEP_COLUMNS].copy()
        print(f"[drop_columns] df.shape : {_df.shape}")
        return _df

    return (drop_columns,)


@app.cell
def _():
    mo.md("""
    ## 2. Tipos de dato
    """)
    return


@app.cell
def _(
    BOOLEAN_FEATURES,
    ID_FEATURES,
    NOMINAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET,
):
    def fix_dtypes(df: pd.DataFrame):

        _df = df.copy()

        _map = {
            "true": True,
            "false": False,
            "1": True,
            "0": False,
            "yes": True,
            "no": False,
            "t": True,
            "f": False,
        }
        for _c in BOOLEAN_FEATURES:
            _s = _df[_c]
            if pd.api.types.is_string_dtype(_s):
                # .str sobre dtype string conserva <NA>; map deja NaN lo que no reconoce
                _s = _s.astype("string").str.strip().str.lower().map(_map)
            # "boolean" (nullable) conserva el faltante: astype("bool") lo convertiría en True
            _df[_c] = _s.astype("boolean")

        # *id -> category (más ligero que object y semánticamente correcto)
        for _c in ID_FEATURES:
            _df[_c] = _df[_c].astype("string").astype("category")

        # Resto de nominales -> object (string nullable)
        for _c in [c for c in NOMINAL_FEATURES if c not in ID_FEATURES]:
            _df[_c] = _df[_c].astype("string")

        # Numéricas y target -> numérico
        for _c in NUMERICAL_FEATURES + [TARGET]:
            _df[_c] = pd.to_numeric(_df[_c], errors="coerce")

        _df.dtypes
        return _df

    return (fix_dtypes,)


@app.cell
def _():
    mo.md("""
    ## 3. Faltantes: se conservan hasta después de dividir

    Esta preparación se aplica a la muestra completa **antes** de separar entrenamiento,
    validación y prueba. Por eso aquí no se calcula ningún estadístico (media, mediana o moda):
    si se imputara aquí, el valor de relleno incorporaría información de validación y prueba.

    - **Numéricas** (`music_duration`, `vq_score`, `duration`) y **booleanas** (`item_mute`):
      se dejan como faltantes. La imputación vive dentro del `Pipeline` de scikit-learn
      (`src/entrenamiento/features.py`): `SimpleImputer` aprende la mediana (numéricas) y el valor
      más frecuente (booleanas) **sólo con entrenamiento** y aplica esos mismos valores a
      validación, prueba y a la API.
    - **Nominales:** `poi_tt_type_name_tiny` ya no se imputa con la moda. Sus faltantes, igual
      que los de `music_id`, `music_author_name` y `city_code`, se tratan como una categoría
      propia (`desconocido`) en `preparar_features`; es una regla fija, sin estadísticos.
    - **Reglas fijas que no dependen de los datos:** las descripciones vacías se rellenan con
      `'NA'` y `diversification_id` faltante con `'Unknown'`. No usan información de ninguna
      partición, así que pueden aplicarse antes de dividir.
    """)
    return


@app.function
def cat_imputation(df: pd.DataFrame) -> pd.DataFrame:
    """Rellenos con constantes: no calculan nada a partir de los datos."""
    _df = df.copy(deep=True)
    _df["desc"] = _df["desc"].fillna("NA")
    _df["diversification_id"] = (
        _df["diversification_id"]
        .astype("string")
        .fillna("Unknown")
        .astype("category")
    )
    return _df


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Filas sin target

    Sólo se eliminan las filas sin `play_count`: sin target no pueden entrenar ni evaluar. Las
    filas con faltantes en otras columnas se conservan para que el `Pipeline` las impute con los
    valores aprendidos en entrenamiento.
    """)
    return


@app.function
def drop_nulls(df: pd.DataFrame, target: str = "play_count") -> pd.DataFrame:
    return df.dropna(subset=[target])


@app.cell
def _():
    mo.md("""
    ## 5. Resultado y faltantes conservados
    """)
    return


@app.cell
def _(df_raw, drop_columns, fix_dtypes):
    df_final = (
        df_raw.pipe(drop_columns)
        .pipe(fix_dtypes)
        .pipe(cat_imputation)
        .pipe(drop_nulls)
    )
    return (df_final,)


@app.cell
def _(df_final):
    _nulos = df_final.isna().sum()
    pd.DataFrame(
        {
            "faltantes": _nulos,
            "porcentaje": (100 * _nulos / len(df_final)).round(3),
        }
    ).query("faltantes > 0")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Comprobación del mapeo t/f

    Conteos de verdaderos, falsos y faltantes de cada booleana en el crudo y después de la
    preparación. Deben coincidir: el mapeo no puede convertir un faltante en `True`. La versión
    anterior usaba `astype("bool")`, que convertía los 1,003 faltantes de `item_mute` en `True`
    (2,282 verdaderos reales pasaban a 3,285).
    """)
    return


@app.cell
def _(BOOLEAN_FEATURES, df_final, df_raw):
    _filas = []
    for _c in BOOLEAN_FEATURES:
        _crudo = df_raw[_c].astype("string").str.strip().str.lower()
        _prep = df_final[_c]
        _filas.append(
            {
                "variable": _c,
                "crudo_t": int((_crudo == "t").sum()),
                "crudo_f": int((_crudo == "f").sum()),
                "crudo_nulos": int(_crudo.isna().sum()),
                "prep_true": int((_prep == True).sum()),  # noqa: E712
                "prep_false": int((_prep == False).sum()),  # noqa: E712
                "prep_nulos": int(_prep.isna().sum()),
            }
        )
    conteos_booleanas = pd.DataFrame(_filas)
    _iguales = (
        (conteos_booleanas["crudo_t"] == conteos_booleanas["prep_true"])
        & (conteos_booleanas["crudo_f"] == conteos_booleanas["prep_false"])
        & (conteos_booleanas["crudo_nulos"] == conteos_booleanas["prep_nulos"])
    )
    # Ninguna fila se elimina por estas columnas, así que los conteos deben ser idénticos
    assert _iguales.all(), "El mapeo t/f cambió algún conteo"
    conteos_booleanas
    return


@app.cell
def _(df_final):
    df_final.describe(include="all").T
    return


@app.cell
def _(ROOT, drop_columns, fix_dtypes):
    app = typer.Typer()

    @app.command()
    def sample():
        df = pd.read_parquet(ROOT / "data" / "raw" / "sample_data.parquet")
        (
            df.pipe(drop_columns)
            .pipe(fix_dtypes)
            .pipe(cat_imputation)
            .pipe(drop_nulls)
            .to_parquet(ROOT / "data" / "interim" / "sample_data.parquet")
        )

    @app.command()
    def complete():
        df = pd.read_parquet(ROOT / "data" / "raw" / "data.parquet")
        (
            df.pipe(drop_columns)
            .pipe(fix_dtypes)
            .pipe(cat_imputation)
            .pipe(drop_nulls)
            .to_parquet(ROOT / "data" / "interim" / "data.parquet")
        )

    if mo.app_meta().mode == "script":
        app()
    return


if __name__ == "__main__":
    app.run()
