"""
Normalización del dataset Turismo Emisivo (Ministerio de Turismo, catalogodatos.gub.uy)
De una sola tabla (OBT) a un modelo normalizado, ANTES de la ingesta con NiFi.

Uso:
    python normalizar_emisivo.py emisivo.csv salida/

Genera un CSV por tabla en la carpeta de salida:
    viaje, gasto, categoria_gasto, perfil_profesional (ocupación + nivel de estudio),
    motivo, departamento, alojamiento, destino, lugar, transporte, transporte_local
"""

import sys
import os
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
GUARDAR_GASTOS_EN_CERO = False # False = no se guardan filas de gasto con importe 0 o vacío

# Columnas de gasto del OBT -> nombre de la categoría
# (ojo: "GatoTransporteLocal" viene mal escrito en el dataset original)
CATEGORIAS_GASTO = {
    "GastoAlojamiento": "Alojamiento",
    "GastoAlimentacion": "Alimentación",
    "GastoTransporteInternac": "Transporte internacional",
    "GatoTransporteLocal": "Transporte local",
    "GastoCultural": "Cultural",
    "GastoTours": "Tours",
    "GastoCompras": "Compras",
    "GastoResto": "Resto",
}


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------
def leer_csv(ruta):
    """Lee el dataset en CSV o en Excel (hoja "Datos") y limpia nombres y valores."""
    if ruta.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(ruta, sheet_name="Datos")
    else:
        for enc in ("utf-8", "latin-1"):
            try:
                df = pd.read_csv(ruta, sep=None, engine="python", encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("No se pudo leer el archivo con utf-8 ni latin-1")

    # saca columnas vacías sin nombre (el Excel trae una al final)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df.columns = df.columns.str.strip()          # quita espacios en los nombres
    # el Excel escribe "de Ingreso" con mayúscula; se unifica con el nombre de los metadatos
    df = df.rename(columns={"Transporte Internacional de Ingreso": "Transporte Internacional de ingreso"})
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype).startswith("str"):
            df[col] = df[col].str.strip()         # quita espacios en los valores de texto
    return df


def crear_dimension(df, pares, col_id, col_nombre):
    """
    Arma una tabla de dimensión a partir de uno o más pares (columna código, columna nombre).
    Si se pasan varios pares (ej. lugar de salida e ingreso), los une en una sola tabla.
    Avisa si un mismo código aparece con más de un nombre.
    """
    partes = []
    for c_id, c_nombre in pares:
        p = df[[c_id, c_nombre]].dropna(subset=[c_id])
        p.columns = [col_id, col_nombre]
        partes.append(p)

    dim = pd.concat(partes).drop_duplicates()

    conflictos = dim[dim.duplicated(subset=col_id, keep=False)]
    if not conflictos.empty:
        print(f"  ⚠ {col_id}: hay códigos con más de un nombre (revisar):")
        print(conflictos.sort_values(col_id).to_string(index=False))
        # nos quedamos con el primer nombre de cada código para que la PK sea única
        dim = dim.drop_duplicates(subset=col_id, keep="first")

    return dim.sort_values(col_id).reset_index(drop=True)


def chequear_integridad(hecho, col_fk, dim, col_pk):
    """Verifica que todos los códigos del hecho existan en la dimensión."""
    faltantes = set(hecho[col_fk].dropna()) - set(dim[col_pk])
    estado = "OK" if not faltantes else f"FALTAN {sorted(faltantes)}"
    print(f"  {col_fk} -> {col_pk}: {estado}")


# ---------------------------------------------------------------------------
# Normalización
# ---------------------------------------------------------------------------
def normalizar(ruta_csv, carpeta_salida):
    print(f"Leyendo {ruta_csv} ...")
    df = leer_csv(ruta_csv)
    print(f"  {len(df)} filas, {len(df.columns)} columnas")

    # 1) Clave primaria del viaje (el OBT no trae una)
    df.insert(0, "id_viaje", range(1, len(df) + 1))

    # 2) Dimensiones simples (ya vienen como código + nombre)
    print("\nCreando dimensiones ...")
    motivo = crear_dimension(df, [("IdMotivo", "Motivo")], "id_motivo", "motivo")
    departamento = crear_dimension(df, [("IdDeptoResidencia", "Departamento")], "id_departamento", "departamento")
    alojamiento = crear_dimension(df, [("IdAlojamiento", "Alojamiento")], "id_alojamiento", "alojamiento")
    destino = crear_dimension(df, [("IdDestino", "Destino")], "id_destino", "destino")

    # 3) Dimensiones compartidas (un mismo catálogo usado en varias columnas)
    lugar = crear_dimension(
        df, [("IdLugarSalida", "Lugar Salida"), ("IdLugarIngreso", "Lugar Ingreso")],
        "id_lugar", "lugar")
    transporte = crear_dimension(
        df, [("IdTranspSalidad", "Transporte Internacional de Salida"),
             ("IdTranspIngreso", "Transporte Internacional de ingreso")],
        "id_transporte", "transporte")
    # El transporte local usa OTRO catálogo (el código 1 es "Auto propio", no "Aereo"),
    # por eso va en una tabla aparte.
    transporte_local = crear_dimension(
        df, [("IdTranspLocal", "Trasporte Local")], "id_transp_local", "transporte_local")

    # 4) País
    # La columna "Pais" NO es el país de destino: es la nacionalidad del viajero
    # (corresponde 1 a 1 con IdNacionalidad). Como decidimos no usar nacionalidad,
    # no se incluye. El destino del viaje está en la columna "Destino".

    # 5) Perfil profesional: une ocupación + nivel de estudio en una sola tabla
    #    (una fila por cada combinación que existe en los datos)
    perfil = (df[["IdOcupacion", "Ocupacion", "IdNivelEstudio", "Estudio"]]
              .drop_duplicates(subset=["IdOcupacion", "IdNivelEstudio"])
              .sort_values(["IdOcupacion", "IdNivelEstudio"]).reset_index(drop=True))
    perfil.insert(0, "id_perfil", range(1, len(perfil) + 1))
    df = df.merge(perfil[["id_perfil", "IdOcupacion", "IdNivelEstudio"]],
                  on=["IdOcupacion", "IdNivelEstudio"], how="left")
    perfil.columns = ["id_perfil", "id_ocupacion", "ocupacion", "id_estudio", "estudio"]

    # 6) Gastos: de 8 columnas a filas (una fila por viaje y categoría)
    print("\nCreando tabla de gastos ...")
    categoria_gasto = pd.DataFrame({
        "id_categoria": range(1, len(CATEGORIAS_GASTO) + 1),
        "categoria": list(CATEGORIAS_GASTO.values()),
    })
    mapa_categoria = dict(zip(CATEGORIAS_GASTO.keys(), categoria_gasto["id_categoria"]))

    gasto = df.melt(id_vars="id_viaje", value_vars=list(CATEGORIAS_GASTO.keys()),
                    var_name="columna_origen", value_name="importe_usd")
    gasto["id_categoria"] = gasto["columna_origen"].map(mapa_categoria)
    gasto = gasto[["id_viaje", "id_categoria", "importe_usd"]]
    if not GUARDAR_GASTOS_EN_CERO:
        gasto = gasto[gasto["importe_usd"].fillna(0) != 0]
    gasto = gasto.sort_values(["id_viaje", "id_categoria"]).reset_index(drop=True)
    print(f"  {len(gasto)} filas de gasto")

    # Control: ¿GastoTotal coincide con la suma de las categorías?
    suma = df[list(CATEGORIAS_GASTO.keys())].fillna(0).sum(axis=1)
    diferencias = (suma - df["GastoTotal"].fillna(0)).abs() > 0.01
    print(f"  Viajes donde GastoTotal != suma de las 8 categorías: {diferencias.sum()} de {len(df)}")
    sin_ti = df[[c for c in CATEGORIAS_GASTO if c != "GastoTransporteInternac"]].fillna(0).sum(axis=1)
    dif_sin_ti = ((sin_ti - df["GastoTotal"].fillna(0)).abs() > 1).sum()
    print(f"  ...y sin contar el transporte internacional: {dif_sin_ti} de {len(df)}"
          " (si da 0, GastoTotal no incluye el pasaje)")

    # 7) Tabla de hechos: viaje (solo códigos, fechas y medidas)
    viaje = pd.DataFrame({
        "id_viaje": df["id_viaje"],
        "fecha_salida": df["FechaSalida"],
        "fecha_entrada": df["FechaEntrada"],
        "estadia": df["Estadia"],
        "gente": df["Gente"],
        "coef": df["Coef"],
        "coef_tot": df["CoefTot"],
        "id_lugar_salida": df["IdLugarSalida"],
        "id_lugar_ingreso": df["IdLugarIngreso"],
        "id_transp_salida": df["IdTranspSalidad"],
        "id_transp_ingreso": df["IdTranspIngreso"],
        "id_transp_local": df["IdTranspLocal"],
        "id_destino": df["IdDestino"],
        "id_departamento": df["IdDeptoResidencia"],
        "id_motivo": df["IdMotivo"],
        "id_alojamiento": df["IdAlojamiento"],
        "id_perfil": df["id_perfil"],
    })
    # IdNacionalidad no se incluye: viene solo como código, sin descripción,
    # y no se usa en ninguna de las preguntas.

    # 8) Chequeos de integridad referencial
    print("\nChequeando integridad referencial ...")
    for fk, dim, pk in [
        ("id_lugar_salida", lugar, "id_lugar"),
        ("id_lugar_ingreso", lugar, "id_lugar"),
        ("id_transp_salida", transporte, "id_transporte"),
        ("id_transp_ingreso", transporte, "id_transporte"),
        ("id_transp_local", transporte_local, "id_transp_local"),
        ("id_destino", destino, "id_destino"),
        ("id_departamento", departamento, "id_departamento"),
        ("id_motivo", motivo, "id_motivo"),
        ("id_alojamiento", alojamiento, "id_alojamiento"),
        ("id_perfil", perfil, "id_perfil"),
    ]:
        chequear_integridad(viaje, fk, dim, pk)
    chequear_integridad(gasto, "id_viaje", viaje, "id_viaje")

    # 9) Exportar
    os.makedirs(carpeta_salida, exist_ok=True)
    tablas = {
        "viaje": viaje, "gasto": gasto, "categoria_gasto": categoria_gasto,
        "perfil_profesional": perfil,
        "motivo": motivo, "departamento": departamento, "alojamiento": alojamiento,
        "destino": destino, "lugar": lugar, "transporte": transporte,
        "transporte_local": transporte_local,
    }
    print(f"\nGuardando en {carpeta_salida}/ ...")
    for nombre, tabla in tablas.items():
        tabla.to_csv(os.path.join(carpeta_salida, f"{nombre}.csv"), index=False, encoding="utf-8")
        print(f"  {nombre}.csv  ({len(tabla)} filas)")
    print("\nListo.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Uso: python normalizar_emisivo.py <emisivo.csv> <carpeta_salida>")
        sys.exit(1)
    normalizar(sys.argv[1], sys.argv[2])
