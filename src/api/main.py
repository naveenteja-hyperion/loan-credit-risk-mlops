from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uuid

from src.utils.api_logger import get_api_logger
from src.inference.predictor import LoanRiskPredictor

# ------------------------------------------------------------------
# App & Logger initialization
# ------------------------------------------------------------------

app = FastAPI(
    title="Loan Credit Risk API",
    description="Production ML API for loan approval prediction",
    version="1.0.0"
)

logger = get_api_logger()
predictor = LoanRiskPredictor()

# ------------------------------------------------------------------
# Request schema
# ------------------------------------------------------------------

class LoanApplication(BaseModel):
    Gender: int
    Married: int
    Dependents: int
    Education: int
    Self_Employed: int
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: float
    Property_Area: int

# ------------------------------------------------------------------
# Middleware: Request logging
# ------------------------------------------------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    logger.info(f"REQUEST START | id={request_id} | path={request.url.path}")

    try:
        response = await call_next(request)
        logger.info(
            f"REQUEST END | id={request_id} | status={response.status_code}"
        )
        return response
    except Exception as e:
        logger.exception(f"REQUEST ERROR | id={request_id}")
        raise e

# ------------------------------------------------------------------
# Global exception handler
# ------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled exception at {request.url.path}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error"}
    )

# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict_loan(application: LoanApplication):
    logger.info("Prediction request received")
    result = predictor.predict(application.dict())
    logger.info(f"Prediction result: {result}")
    return result
