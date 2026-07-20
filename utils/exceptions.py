# -*- coding: utf-8 -*-
class AgentError(Exception):
    pass
class DataLoadError(AgentError):
    pass
class DataCleanError(AgentError):
    pass
class AnalysisError(AgentError):
    pass
class VisualizeError(AgentError):
    pass
class ParseError(AgentError):
    pass
class ConfigError(AgentError):
    pass
