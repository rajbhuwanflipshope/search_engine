from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


class ProductSearchResult(BaseModel):
    product_id: str = Field(..., description="Unique product ID")
    title: str = Field(..., description="Product title")
    price: Optional[float] = Field(None, description="Current selling price in INR")
    mrp: Optional[float] = Field(None, description="Maximum retail price in INR")
    discount: Optional[float] = Field(None, description="Discount percentage")
    brand: Optional[str] = Field(None, description="Brand name")
    category_name: Optional[str] = Field(None, description="Parent category name")
    subcategory_name: Optional[str] = Field(None, description="Subcategory name")
    sub_cat_id: Optional[str] = Field(None, description="Subcategory ID")
    sid: Optional[int] = Field(None, description="Store ID (e.g. 1: Flipkart, 2: Amazon, 13: Croma)")
    store_name: Optional[str] = Field(None, description="Store display name")
    image_url: Optional[str] = Field(None, description="Product image URL")
    url: Optional[str] = Field(None, description="Store / redirect URL")
    score: Optional[float] = Field(None, description="Normalized relevance score (0-100%)")
    badge: Optional[str] = Field(None, description="Match quality badge (e.g. EXACT TITLE MATCH, DIRECT TITLE VARIANT)")


class SearchRequest(BaseModel):
    query: str = Field(..., description="User search query string")
    page: int = Field(1, ge=1, description="Page number")
    limit: int = Field(20, ge=1, le=100, description="Items per page")
    sort_by: Optional[str] = Field(None, description="'relevance', 'Price: Low to High', 'Price: High to Low'")
    store_ids: Optional[List[int]] = Field(None, description="List of store IDs to filter by")
    min_price: Optional[float] = Field(None, description="Minimum price filter in INR")
    max_price: Optional[float] = Field(None, description="Maximum price filter in INR")
    include_products: bool = Field(False, description="Whether to include full product details")


class SearchResponse(BaseModel):
    query: str = Field(..., description="Original user search query")
    total_matches: int = Field(..., description="Total count of matching products found")
    results: List[str] = Field(default_factory=list, description="List of matching product _ids")
    products: Optional[List[ProductSearchResult]] = Field(None, description="Detailed product items if include_products=True")


class HealthResponse(BaseModel):
    status: str = Field(..., description="Overall service status (healthy/degraded)")
    opensearch: str = Field(..., description="OpenSearch connection status")
    mongodb: str = Field(..., description="MongoDB connection status")


class ProductIngestItem(BaseModel):
    product_id: str = Field(..., description="Unique product ID (e.g. MongoDB _id or retailer SKU)")
    title: str = Field(..., description="Product title")
    category: Optional[str] = Field(None, description="Category code or ID (e.g. '2')")
    sub_cat_id: Optional[str] = Field(None, description="Subcategory ID (e.g. '201')")
    category_name: Optional[str] = Field(None, description="Category display name (auto-inferred from sub_cat_id if omitted)")
    subcategory_name: Optional[str] = Field(None, description="Subcategory display name (auto-inferred from sub_cat_id if omitted)")
    price: Optional[float] = Field(None, description="Current price in INR")
    brand: Optional[str] = Field(None, description="Brand name")
    sid: Optional[int] = Field(None, description="Store ID (e.g. 1: Flipkart, 2: Amazon)")


class IndexResult(BaseModel):
    product_id: str = Field(..., description="Product ID that was processed")
    status: str = Field(..., description="'indexed' or 'failed'")
    error: Optional[str] = Field(None, description="Error message if indexing failed")


class IndexResponse(BaseModel):
    success: bool = Field(..., description="Overall operation status")
    indexed: int = Field(..., description="Number of products successfully indexed")
    failed: int = Field(0, description="Number of products that failed to index")
    message: str = Field(..., description="Summary status message")
    results: List[IndexResult] = Field(default_factory=list, description="Detailed per-item indexing result")


class DeleteProductResponse(BaseModel):
    product_id: str = Field(..., description="Product ID to remove")
    success: bool = Field(..., description="Whether the deletion succeeded")
    message: str = Field(..., description="Result message")
