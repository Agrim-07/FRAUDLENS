"""Errors that a user of FraudLens can fix. The command line prints them without a stack trace."""


class FraudLensError(Exception):
    """Base class of every expected error."""


class DataError(FraudLensError):
    """The transaction file is missing, unreadable or breaks a rule."""


class ArtifactError(FraudLensError):
    """A saved model is missing, damaged or made with another version."""
