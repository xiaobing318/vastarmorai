"""Business outcomes shared by manual and official analysis."""

from vastarmorai_mcp_materials.evidence_projection import MAX_ATTEMPTS as MAX_ATTEMPTS


class EmptyMaterial(ValueError):
    """The model explicitly classified the supplied content as uninformative."""

    def __init__(self, *, skipped: list[str] | None = None, has_visual: bool = False,
                 skip_details: list[dict] | None = None, skip_layout: str = ""):
        super().__init__("模型未发现有效信息，已跳过")
        self.skipped = skipped or []
        self.has_visual = has_visual
        self.skip_details = skip_details or []
        self.skip_layout = skip_layout


class MissingSummary(ValueError):
    """A completed inference supplied no usable summary at this source position."""

    def __init__(self, location: str = "", *, attempts: int = 1, terminal: bool = False,
                 blocked: bool = False):
        super().__init__("未取得有效的理解摘要")
        self.location = location
        self.attempts = attempts
        self.terminal = terminal
        self.blocked = blocked
