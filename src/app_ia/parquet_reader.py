"""Leitor otimizado de arquivos Parquet com suporte a leitura em lotes e múltiplos arquivos."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class ParquetFileInfo:
    """Metadados de um arquivo Parquet."""

    path: Path
    num_rows: int
    num_row_groups: int
    columns: list[str]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["path"] = str(self.path)
        return result


class ParquetReader:
    """Leitor de arquivos Parquet baseado em pyarrow com leitura em stream/lotes.

    Projetado para lidar eficientemente com datasets de grande escala (como arquivos
    de vários gigabytes) sem sobrecarregar a memória RAM.
    """

    CANDIDATE_TEXT_COLUMNS = ["text", "content", "body", "sentence", "prompt", "corpus"]

    def __init__(
        self,
        source: Path | str | list[Path | str],
        default_text_column: str = "text",
    ) -> None:
        self.default_text_column = default_text_column
        self.files = self._resolve_source_files(source)
        if not self.files:
            raise FileNotFoundError(f"Nenhum arquivo Parquet encontrado na fonte informada: {source}")

    @staticmethod
    def _resolve_source_files(source: Path | str | list[Path | str]) -> list[Path]:
        """Localiza e valida os arquivos Parquet a partir de um arquivo, diretório ou lista."""
        if isinstance(source, (list, tuple)):
            resolved: list[Path] = []
            for item in source:
                path = Path(item)
                if path.is_file() and path.suffix.lower() == ".parquet":
                    resolved.append(path)
                elif path.is_dir():
                    resolved.extend(sorted(path.glob("*.parquet")))
                else:
                    raise FileNotFoundError(f"Arquivo ou diretório Parquet não encontrado: {item}")
            return sorted(set(resolved))

        single_path = Path(source)
        if not single_path.exists():
            raise FileNotFoundError(f"Caminho não encontrado: {single_path}")

        if single_path.is_file():
            if single_path.suffix.lower() != ".parquet":
                raise ValueError(f"O arquivo informado não possui extensão .parquet: {single_path}")
            return [single_path]

        if single_path.is_dir():
            return sorted(single_path.glob("*.parquet"))

        return []

    def inspect_files(self) -> list[ParquetFileInfo]:
        """Obtém metadados de cada arquivo Parquet sem ler o conteúdo das colunas."""
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "Leitura de arquivos Parquet requer `pyarrow` instalado. "
                "Execute `pip install pyarrow`."
            ) from exc

        infos: list[ParquetFileInfo] = []
        for file_path in self.files:
            parquet_file = pq.ParquetFile(str(file_path))
            metadata = parquet_file.metadata
            schema = parquet_file.schema_arrow
            infos.append(
                ParquetFileInfo(
                    path=file_path,
                    num_rows=metadata.num_rows,
                    num_row_groups=metadata.num_row_groups,
                    columns=list(schema.names),
                )
            )
        return infos

    def get_total_rows(self) -> int:
        """Retorna o número total de registros somando todos os arquivos da fonte."""
        return sum(info.num_rows for info in self.inspect_files())

    def resolve_text_column(
        self, available_columns: list[str], preferred_column: str | None = None
    ) -> str:
        """Determina a coluna de texto a ser extraída com base nas colunas disponíveis."""
        target = preferred_column or self.default_text_column
        if target in available_columns:
            return target

        for candidate in self.CANDIDATE_TEXT_COLUMNS:
            if candidate in available_columns:
                return candidate

        raise KeyError(
            f"Coluna de texto '{target}' não encontrada. "
            f"Colunas disponíveis: {available_columns}"
        )

    def iter_texts(
        self,
        text_column: str | None = None,
        max_records: int | None = None,
        offset: int = 0,
        batch_size: int = 1000,
    ) -> Iterator[dict[str, Any]]:
        """Itera sobre os textos extraídos de forma streaming e com baixo consumo de memória.

        Yields:
            dict contendo:
                - index: índice sequencial global (0-indexed a partir do primeiro emitido)
                - text: texto extraído
                - source_file: nome do arquivo parquet de origem
                - source_path: caminho completo do arquivo parquet
        """
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "Leitura de arquivos Parquet requer `pyarrow` instalado."
            ) from exc

        if offset < 0:
            raise ValueError("O offset não pode ser negativo")
        if max_records is not None and max_records <= 0:
            return

        skipped = 0
        emitted = 0

        for file_path in self.files:
            parquet_file = pq.ParquetFile(str(file_path))
            columns = parquet_file.schema_arrow.names
            col_name = self.resolve_text_column(columns, text_column)

            file_rows = parquet_file.metadata.num_rows

            # Otimização: se o arquivo inteiro está dentro do intervalo a ser ignorado pelo offset
            if skipped + file_rows <= offset:
                skipped += file_rows
                continue

            for batch in parquet_file.iter_batches(batch_size=batch_size, columns=[col_name]):
                texts = batch.column(0).to_pylist()
                for raw_text in texts:
                    if skipped < offset:
                        skipped += 1
                        continue

                    if raw_text is not None:
                        text_str = str(raw_text).strip()
                        if text_str:
                            yield {
                                "index": emitted,
                                "text": text_str,
                                "source_file": file_path.name,
                                "source_path": str(file_path),
                            }
                            emitted += 1
                            if max_records is not None and emitted >= max_records:
                                return

    def read_slice(
        self,
        start: int = 0,
        length: int = 1000,
        text_column: str | None = None,
    ) -> list[dict[str, Any]]:
        """Lê uma fatia específica de registros a partir de um índice inicial."""
        return list(
            self.iter_texts(
                text_column=text_column,
                max_records=length,
                offset=start,
            )
        )


def read_parquet_metadata(source: Path | str | list[Path | str]) -> dict[str, Any]:
    """Função utilitária para inspecionar arquivos Parquet."""
    reader = ParquetReader(source)
    file_infos = reader.inspect_files()
    return {
        "files_count": len(file_infos),
        "total_rows": sum(f.num_rows for f in file_infos),
        "files": [f.to_dict() for f in file_infos],
    }


def stream_parquet_texts(
    source: Path | str | list[Path | str],
    text_column: str = "text",
    max_records: int | None = None,
    offset: int = 0,
    batch_size: int = 1000,
) -> Iterator[dict[str, Any]]:
    """Função utilitária para iterar sobre os textos de arquivos Parquet."""
    reader = ParquetReader(source, default_text_column=text_column)
    return reader.iter_texts(
        text_column=text_column,
        max_records=max_records,
        offset=offset,
        batch_size=batch_size,
    )


__all__ = [
    "ParquetFileInfo",
    "ParquetReader",
    "read_parquet_metadata",
    "stream_parquet_texts",
]
