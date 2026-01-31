#!/usr/bin/env python3
"""
News MCP Server
Provides access to news articles via NewsAPI
"""

import asyncio
import json
import logging
import os
import sys
from typing import Any, Dict, Optional
from datetime import datetime, timedelta

import requests
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stderr)]
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class NewsService:
    """Service for fetching news data from NewsAPI"""
    
    def __init__(self):
        self.api_key = os.getenv("NEWSAPI_API_KEY")
        if not self.api_key:
            raise ValueError("NEWSAPI_API_KEY environment variable is required")
        
        self.base_url = "https://newsapi.org/v2"
    
    async def get_top_headlines(
        self, 
        country: Optional[str] = None,
        category: Optional[str] = None,
        query: Optional[str] = None,
        page_size: int = 10
    ) -> Dict[str, Any]:
        """
        Get top headlines
        
        Args:
            country: Country code (e.g., 'us', 'gb', 'in')
            category: Category (business, entertainment, general, health, science, sports, technology)
            query: Keywords or phrases to search for
            page_size: Number of results to return (max 100)
        """
        try:
            url = f"{self.base_url}/top-headlines"
            params = {
                "apiKey": self.api_key,
                "pageSize": min(page_size, 100)
            }
            
            if country:
                params["country"] = country
            if category:
                params["category"] = category
            if query:
                params["q"] = query
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if data.get("status") != "ok":
                return {"error": data.get("message", "Unknown error")}
            
            articles = []
            for article in data.get("articles", []):
                articles.append({
                    "title": article.get("title"),
                    "description": article.get("description"),
                    "source": article.get("source", {}).get("name"),
                    "author": article.get("author"),
                    "url": article.get("url"),
                    "publishedAt": article.get("publishedAt"),
                    "content": article.get("content")
                })
            
            return {
                "status": "ok",
                "totalResults": data.get("totalResults", 0),
                "articles": articles
            }
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching top headlines: {e}")
            return {"error": str(e)}
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return {"error": str(e)}
    
    async def search_news(
        self,
        query: str,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        language: str = "en",
        sort_by: str = "publishedAt",
        page_size: int = 10
    ) -> Dict[str, Any]:
        """
        Search for news articles
        
        Args:
            query: Keywords or phrases to search for
            from_date: Date to search from (YYYY-MM-DD)
            to_date: Date to search to (YYYY-MM-DD)
            language: Language code (e.g., 'en', 'es', 'fr')
            sort_by: Sort by (relevancy, popularity, publishedAt)
            page_size: Number of results to return (max 100)
        """
        try:
            url = f"{self.base_url}/everything"
            params = {
                "apiKey": self.api_key,
                "q": query,
                "language": language,
                "sortBy": sort_by,
                "pageSize": min(page_size, 100)
            }
            
            if from_date:
                params["from"] = from_date
            if to_date:
                params["to"] = to_date
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if data.get("status") != "ok":
                return {"error": data.get("message", "Unknown error")}
            
            articles = []
            for article in data.get("articles", []):
                articles.append({
                    "title": article.get("title"),
                    "description": article.get("description"),
                    "source": article.get("source", {}).get("name"),
                    "author": article.get("author"),
                    "url": article.get("url"),
                    "publishedAt": article.get("publishedAt"),
                    "content": article.get("content")
                })
            
            return {
                "status": "ok",
                "totalResults": data.get("totalResults", 0),
                "articles": articles
            }
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error searching news: {e}")
            return {"error": str(e)}
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return {"error": str(e)}
    
    async def get_sources(
        self,
        category: Optional[str] = None,
        language: Optional[str] = None,
        country: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get available news sources
        
        Args:
            category: Category filter
            language: Language filter
            country: Country filter
        """
        try:
            url = f"{self.base_url}/sources"
            params = {
                "apiKey": self.api_key
            }
            
            if category:
                params["category"] = category
            if language:
                params["language"] = language
            if country:
                params["country"] = country
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if data.get("status") != "ok":
                return {"error": data.get("message", "Unknown error")}
            
            sources = []
            for source in data.get("sources", []):
                sources.append({
                    "id": source.get("id"),
                    "name": source.get("name"),
                    "description": source.get("description"),
                    "url": source.get("url"),
                    "category": source.get("category"),
                    "language": source.get("language"),
                    "country": source.get("country")
                })
            
            return {
                "status": "ok",
                "sources": sources
            }
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching sources: {e}")
            return {"error": str(e)}
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return {"error": str(e)}


def create_error_response(request_id: Any, code: int, message: str) -> Dict[str, Any]:
    """Create a properly formatted JSON-RPC 2.0 error response"""
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {
            "code": code,
            "message": message
        }
    }


def create_success_response(request_id: Any, result: Any) -> Dict[str, Any]:
    """Create a properly formatted JSON-RPC 2.0 success response"""
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": result
    }


async def run_mcp_server():
    """Run a simple MCP server using stdin/stdout with PROPER JSON-RPC 2.0 format"""
    
    try:
        # Test API key
        api_key = os.getenv("NEWSAPI_API_KEY")
        if not api_key:
            logger.error("ERROR: NEWSAPI_API_KEY environment variable is required")
            logger.error("Create a .env file with: NEWSAPI_API_KEY=your_api_key")
            sys.exit(1)
        
        logger.info("Starting News MCP Server (JSON-RPC 2.0 compliant)...")
        
        # Initialize service
        news_service = NewsService()
        
        while True:
            # Read a line from stdin
            line = await asyncio.get_event_loop().run_in_executor(None, sys.stdin.readline)
            
            if not line:
                break
            
            line = line.strip()
            if not line:
                continue
            
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                logger.error(f"Invalid JSON received: {line[:100]}...")
                continue
            
            # REQUIRED FIELDS FOR JSON-RPC 2.0
            jsonrpc = request.get("jsonrpc")
            method = request.get("method")
            request_id = request.get("id")
            params = request.get("params", {})
            
            # Validate JSON-RPC 2.0
            if jsonrpc != "2.0":
                response = create_error_response(
                    request_id,
                    -32600,
                    message="Invalid Request: jsonrpc must be '2.0'"
                )
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
                continue
            
            # Handle different methods
            if method == "initialize":
                response = create_success_response(request_id, {
                    "protocolVersion": "1.0",
                    "serverInfo": {
                        "name": "news-mcp-server",
                        "version": "1.0.0"
                    },
                    "capabilities": {
                        "tools": {
                            "get_top_headlines": {
                                "description": "Get top headlines from NewsAPI",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "country": {"type": "string", "description": "Country code (e.g., 'us', 'gb', 'in')"},
                                        "category": {"type": "string", "description": "Category (business, entertainment, general, health, science, sports, technology)"},
                                        "query": {"type": "string", "description": "Search query"},
                                        "page_size": {"type": "integer", "description": "Number of results (max 100)", "default": 10}
                                    }
                                }
                            },
                            "search_news": {
                                "description": "Search for news articles",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string", "description": "Search query (required)"},
                                        "from_date": {"type": "string", "description": "Start date (YYYY-MM-DD)"},
                                        "to_date": {"type": "string", "description": "End date (YYYY-MM-DD)"},
                                        "language": {"type": "string", "description": "Language code", "default": "en"},
                                        "sort_by": {"type": "string", "description": "Sort by (relevancy, popularity, publishedAt)", "default": "publishedAt"},
                                        "page_size": {"type": "integer", "description": "Number of results (max 100)", "default": 10}
                                    },
                                    "required": ["query"]
                                }
                            },
                            "get_sources": {
                                "description": "Get available news sources",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "category": {"type": "string", "description": "Category filter"},
                                        "language": {"type": "string", "description": "Language filter"},
                                        "country": {"type": "string", "description": "Country filter"}
                                    }
                                }
                            }
                        }
                    }
                })
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
            
            elif method == "tools/list":
                response = create_success_response(request_id, {
                    "tools": [
                        {
                            "name": "get_top_headlines",
                            "description": "Get top headlines from NewsAPI",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "country": {"type": "string"},
                                    "category": {"type": "string"},
                                    "query": {"type": "string"},
                                    "page_size": {"type": "integer"}
                                }
                            }
                        },
                        {
                            "name": "search_news",
                            "description": "Search for news articles",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string"},
                                    "from_date": {"type": "string"},
                                    "to_date": {"type": "string"},
                                    "language": {"type": "string"},
                                    "sort_by": {"type": "string"},
                                    "page_size": {"type": "integer"}
                                },
                                "required": ["query"]
                            }
                        },
                        {
                            "name": "get_sources",
                            "description": "Get available news sources",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "category": {"type": "string"},
                                    "language": {"type": "string"},
                                    "country": {"type": "string"}
                                }
                            }
                        }
                    ]
                })
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
            
            elif method == "tools/call":
                arguments = params.get("arguments", {})
                tool_name = params.get("name", "")
                
                if tool_name == "get_top_headlines":
                    country = arguments.get("country")
                    category = arguments.get("category")
                    query = arguments.get("query")
                    page_size = arguments.get("page_size", 10)
                    
                    result = await news_service.get_top_headlines(country, category, query, page_size)
                    
                    if "error" in result:
                        text_content = f"❌ Error: {result['error']}"
                    else:
                        # Format the headlines nicely
                        articles = result.get("articles", [])
                        text_content = f"📰 Top Headlines ({result.get('totalResults', 0)} total results)\n\n"
                        
                        for i, article in enumerate(articles, 1):
                            text_content += f"{i}. **{article['title']}**\n"
                            text_content += f"   Source: {article['source']}\n"
                            if article.get('author'):
                                text_content += f"   Author: {article['author']}\n"
                            if article.get('description'):
                                text_content += f"   {article['description']}\n"
                            text_content += f"   URL: {article['url']}\n"
                            text_content += f"   Published: {article['publishedAt']}\n\n"
                    
                    response = create_success_response(request_id, {
                        "content": [
                            {
                                "type": "text",
                                "text": text_content
                            }
                        ]
                    })
                
                elif tool_name == "search_news":
                    query = arguments.get("query")
                    
                    if not query:
                        response = create_error_response(
                            request_id,
                            -32602,
                            message="Invalid params: 'query' parameter is required"
                        )
                    else:
                        from_date = arguments.get("from_date")
                        to_date = arguments.get("to_date")
                        language = arguments.get("language", "en")
                        sort_by = arguments.get("sort_by", "publishedAt")
                        page_size = arguments.get("page_size", 10)
                        
                        result = await news_service.search_news(
                            query, from_date, to_date, language, sort_by, page_size
                        )
                        
                        if "error" in result:
                            text_content = f"❌ Error: {result['error']}"
                        else:
                            articles = result.get("articles", [])
                            text_content = f"🔍 Search Results for '{query}' ({result.get('totalResults', 0)} total results)\n\n"
                            
                            for i, article in enumerate(articles, 1):
                                text_content += f"{i}. **{article['title']}**\n"
                                text_content += f"   Source: {article['source']}\n"
                                if article.get('author'):
                                    text_content += f"   Author: {article['author']}\n"
                                if article.get('description'):
                                    text_content += f"   {article['description']}\n"
                                text_content += f"   URL: {article['url']}\n"
                                text_content += f"   Published: {article['publishedAt']}\n\n"
                        
                        response = create_success_response(request_id, {
                            "content": [
                                {
                                    "type": "text",
                                    "text": text_content
                                }
                            ]
                        })
                
                elif tool_name == "get_sources":
                    category = arguments.get("category")
                    language = arguments.get("language")
                    country = arguments.get("country")
                    
                    result = await news_service.get_sources(category, language, country)
                    
                    if "error" in result:
                        text_content = f"❌ Error: {result['error']}"
                    else:
                        sources = result.get("sources", [])
                        text_content = f"📡 News Sources ({len(sources)} sources)\n\n"
                        
                        for i, source in enumerate(sources, 1):
                            text_content += f"{i}. **{source['name']}**\n"
                            text_content += f"   ID: {source['id']}\n"
                            text_content += f"   Description: {source['description']}\n"
                            text_content += f"   Category: {source['category']} | Language: {source['language']} | Country: {source['country']}\n"
                            text_content += f"   URL: {source['url']}\n\n"
                    
                    response = create_success_response(request_id, {
                        "content": [
                            {
                                "type": "text",
                                "text": text_content
                            }
                        ]
                    })
                
                else:
                    response = create_error_response(
                        request_id,
                        -32601,
                        message=f"Method not found: {tool_name}"
                    )
                
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
            
            else:
                # Unknown method
                response = create_error_response(
                    request_id,
                    -32601,
                    message=f"Method not found: {method}"
                )
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
            
            # Log for debugging
            logger.info(f"Processed request: {method}")
            
            # Error handling for processing errors
            try:
                pass
            except Exception as e:
                logger.error(f"Error processing request: {e}", exc_info=True)
                # Send error response even for processing errors
                response = create_error_response(
                    request_id, None,  # Use None if we don't have request_id
                    -32603,
                    message=f"Internal error: {str(e)}"
                )
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
    
    except KeyboardInterrupt:
        logger.info("Shutting down News MCP Server...")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


async def main():
    """Main entry point"""
    try:
        await run_mcp_server()
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())