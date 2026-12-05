"""Exception hierarchy. Every failure the engine can raise derives from BondEngineError."""


class BondEngineError(ValueError):
    """Base class: bad input or an unsolvable request."""


class InvalidTermsError(BondEngineError):
    """The term sheet is internally inconsistent or violates a supported convention."""


class InvalidRequestError(BondEngineError):
    """The pricing request (settlement date, quote, ...) is not valid for this bond."""


class ConvergenceError(BondEngineError):
    """A root-finder could not bracket or converge on a solution."""
