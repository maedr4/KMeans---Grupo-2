"""
Genera datos/clientes_rfm.csv a partir del conjunto UCI Online Retail.

Origen: D. Chen, "Online Retail", UCI Machine Learning Repository, 2015.
        https://doi.org/10.24432/C5BW33  (licencia CC BY 4.0)
Contenido: 541 909 líneas de factura de una tienda online del Reino Unido
           (01/12/2010 a 09/12/2011).

Solo hace falta correrlo una vez (el CSV ya está en el repositorio):
    1. Descargar https://archive.ics.uci.edu/static/public/352/online+retail.zip
    2. Descomprimir "Online Retail.xlsx" en datos/crudos/
    3. python datos/preparar_clientes.py

Resultado: una fila por cliente con las variables RFM:
    recencia   = días desde su última compra hasta el día siguiente a la última fecha del conjunto
    frecuencia = número de facturas distintas
    monto      = gasto total en libras (cantidad * precio unitario)
"""

from pathlib import Path

import pandas as pd

CARPETA = Path(__file__).resolve().parent
ENTRADA = CARPETA / "crudos" / "Online Retail.xlsx"
SALIDA = CARPETA / "clientes_rfm.csv"


def limpiar(df):
    """Quita filas que no representan compras reales de un cliente identificado."""
    df = df.dropna(subset=["CustomerID"])                         # sin cliente
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]    # facturas canceladas
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]        # devoluciones o errores
    return df.assign(Importe=df["Quantity"] * df["UnitPrice"])


def calcular_rfm(df):
    """Agrega las líneas de factura por cliente (recencia, frecuencia, monto)."""
    fecha_referencia = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        ultima_compra=("InvoiceDate", "max"),
        frecuencia=("InvoiceNo", "nunique"),
        monto=("Importe", "sum"),
        pais=("Country", "first"),
    )
    rfm["recencia"] = (fecha_referencia - rfm["ultima_compra"]).dt.days
    rfm = rfm.reset_index().rename(columns={"CustomerID": "cliente"})
    rfm["cliente"] = rfm["cliente"].astype(int)
    rfm["monto"] = rfm["monto"].round(2)
    return rfm[["cliente", "recencia", "frecuencia", "monto", "pais"]]


def main():
    print(f"Leyendo {ENTRADA.name} (puede tardar ~1 minuto)...")
    crudo = pd.read_excel(ENTRADA)
    compras = limpiar(crudo)
    rfm = calcular_rfm(compras)
    rfm.to_csv(SALIDA, index=False)
    print(f"{len(crudo):,} líneas -> {len(compras):,} compras válidas -> "
          f"{len(rfm):,} clientes guardados en {SALIDA.name}")


if __name__ == "__main__":
    main()
