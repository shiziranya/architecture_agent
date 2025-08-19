class RAGResult:
    def __init__(self,score:float = None,
                 source:str = None,
                 content:str = None) -> None:
        self.source: str = source
        self.content: str = content
        self.score: float = score