"""Formato compartido para las duraciones del TP."""


def formatear_duracion(segundos: float) -> str:
    horas, resto = divmod(round(segundos), 3600)
    minutos, segundos_enteros = divmod(resto, 60)
    return f"{horas:02d}:{minutos:02d}:{segundos_enteros:02d}"
