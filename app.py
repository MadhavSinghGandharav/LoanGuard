from typing import Annotated, Literal, Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib
from enum import Enum


class HomeOwnership(str, Enum):
    MORTGAGE = "MORTGAGE"
    OWN = "OWN"
    RENT = "RENT"
    ANY = "ANY"
    OTHER = "OTHER"
    NONE = "NONE"


class VerificationStatus(str, Enum):
    VERIFIED = "Verified"
    NOT_VERIFIED = "Not Verified"
    SOURCE_VERIFIED = "Source Verified"


class Purpose(str, Enum):
    DEBT_CONSOLIDATION = "debt_consolidation"
    CREDIT_CARD = "credit_card"
    OTHER = "other"
    HOME_IMPROVEMENT = "home_improvement"
    CAR = "car"
    SMALL_BUSINESS = "small_business"
    MAJOR_PURCHASE = "major_purchase"
    MOVING = "moving"
    VACATION = "vacation"
    WEDDING = "wedding"
    MEDICAL = "medical"
    HOUSE = "house"
    RENEWABLE_ENERGY = "renewable_energy"
    EDUCATIONAL = "educational"


class Data(BaseModel):

    loan_amnt: Annotated[
        float,
        Field(
            gt=0,
            description="Requested loan amount",
            examples=[10000]
        )
    ]

    term: Annotated[
        Literal[3, 5],
        Field(
            description="Loan term in years",
            examples=[3]
        )
    ]

    emp_length: Annotated[
        Optional[int],
        Field(
            ge=0,
            description="Employment length in years",
            examples=[5]
        )
    ] = None

    home_ownership: Annotated[
        HomeOwnership,
        Field(
            description="Home ownership status",
            examples=["RENT"]
        )
    ]

    annual_inc: Annotated[
        float,
        Field(
            gt=1000,
            description="Annual income",
            examples=[60000]
        )
    ]

    verification_status: Annotated[
        VerificationStatus,
        Field(
            description="Income verification status",
            examples=["Verified"]
        )
    ]

    purpose: Annotated[
        Purpose,
        Field(
            description="Purpose of the loan",
            examples=["debt_consolidation"]
        )
    ]

    dti: Annotated[
        float,
        Field(
            ge=0,
            description="Debt-to-income ratio",
            examples=[18.5]
        )
    ]

    delinq_2yrs: Annotated[
        Optional[float],
        Field(
            ge=0,
            le=50,
            description="Delinquencies in last 2 years",
            examples=[0]
        )
    ] = None

    inq_last_6mths: Annotated[
        Optional[float],
        Field(
            ge=0,
            le=50,
            description="Credit inquiries in last 6 months",
            examples=[1]
        )
    ] = None

    open_acc: Annotated[
        Optional[float],
        Field(
            ge=0,
            le=200,
            description="Number of open credit accounts",
            examples=[10]
        )
    ] = None

    pub_rec: Annotated[
        Optional[float],
        Field(
            ge=0,
            le=100,
            description="Number of public records",
            examples=[0]
        )
    ] = None

    revol_bal: Annotated[
        float,
        Field(
            ge=0,
            description="Current revolving balance",
            examples=[12000]
        )
    ]

    revol_util: Annotated[
        Optional[float],
        Field(
            ge=0,
            description="Revolving utilization percentage",
            examples=[45.0]
        )
    ] = None

    total_acc: Annotated[
        Optional[float],
        Field(
            ge=1,
            le=300,
            description="Total number of credit accounts",
            examples=[22]
        )
    ] = None


app = FastAPI()
model = joblib.load("assets/model.pkl")
pipeline = joblib.load("assets/pipeline.pkl")


@app.get("/")
def home():
    return {
        "message": "API running",
        "status": "healthy",
        "model": "xgboost"
    }

@app.post("/predict")
def predict(data: Data):
    

    df = pd.DataFrame([data.model_dump()])

    query = pipeline.transform(df)

    prediction = int(model.predict(query)[0])

    probability = float(
        model.predict_proba(query)[0][0]
    )

    return {
        "prediction": prediction,
        "default_probability": round(probability, 4)
    }
