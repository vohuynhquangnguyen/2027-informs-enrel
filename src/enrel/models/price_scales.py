"""The scale on which a model learns prices.

Tree models cannot forecast below the prices they learned for the lowest fuel level in
their training window. Learning price divided by fuel lets a fall in fuel pass straight
into the forecast, even at fuel levels the trees never saw.
"""


class AbsolutePriceScale:
    def encode(self, prices, features):
        return prices

    def decode(self, values, features):
        return values


class FuelRelativeScale:
    def encode(self, prices, features):
        return prices / features["fuel_last"].to_numpy()

    def decode(self, values, features):
        return values * features["fuel_last"].to_numpy()
