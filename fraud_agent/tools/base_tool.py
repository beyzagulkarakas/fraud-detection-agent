"""
tools/base_tool.py
──────────────────
Tüm agent tool'larının türediği soyut temel sınıf.

SOLID bağlantısı:
  O (Open/Closed)  : Yeni bir tool eklemek için bu dosyayı değiştirmezsin,
                     sadece BaseTool'dan türeyen yeni bir sınıf yazarsın.
  L (Liskov)       : Agent tüm tool'lara BaseTool gözüyle bakar;
                     hangi somut sınıfı koyarsan koy davranış değişmez.
  I (Interface Seg): Tool arayüzü kasıtlı olarak minimal tutuldu —
                     run(input) → output. Her tool sadece kendi işini yapar.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    """
    Tüm tool'ların döndürdüğü standart yapı.

    Attributes
    ----------
    tool_name : str
        Sonucu üreten tool'un adı.
    success : bool
        Tool başarıyla çalıştı mı?
    data : dict
        Tool'un ürettiği veri — içerik tool'a göre farklılık gösterir.
    error : str | None
        Hata varsa mesajı, yoksa None.
    """
    tool_name: str
    success:   bool
    data:      dict = field(default_factory=dict)
    error:     str | None = None

    def __repr__(self) -> str:
        status = "✓" if self.success else "✗"
        return f"ToolResult[{status} {self.tool_name}] data_keys={list(self.data.keys())}"


class BaseTool(ABC):
    """
    Tüm fraud agent tool'larının soyut temel sınıfı.

    Subclass'lar yalnızca `run` metodunu implement etmek zorundadır.
    `safe_run`, hata yönetimini merkezi olarak sağlar; subclass'ların
    try/except yazmasına gerek kalmaz.
    """

    @property
    def name(self) -> str:
        """Tool'un adı — log ve çıktılarda kullanılır."""
        return self.__class__.__name__

    @abstractmethod
    def run(self, input_data: dict) -> ToolResult:
        """
        Tool'un ana çalışma metodu.

        Parameters
        ----------
        input_data : dict
            Tool'a özgü giriş verisi. Her tool beklediği anahtarları
            kendi docstring'inde belirtir.

        Returns
        -------
        ToolResult
            İşlem sonucu.
        """
        ...

    def safe_run(self, input_data: dict) -> ToolResult:
        """
        `run` metodunu güvenli şekilde çağırır.
        Beklenmedik bir hata olursa success=False döndürür,
        programı çökertemez.
        """
        try:
            return self.run(input_data)
        except Exception as exc:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=str(exc),
            )
