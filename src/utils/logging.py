"""Logging utilities and configuration."""

import logging
import logging.config
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

from ..config import settings


class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry['exception'] = self.formatException(record.exc_info)
        
        # Add extra fields
        for key, value in record.__dict__.items():
            if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
                          'filename', 'module', 'lineno', 'funcName', 'created',
                          'msecs', 'relativeCreated', 'thread', 'threadName',
                          'processName', 'process', 'message', 'exc_info', 'exc_text',
                          'stack_info']:
                log_entry[key] = value
        
        return json.dumps(log_entry, default=str)


def setup_logging(log_level: str = None, log_format: str = None, 
                  log_file: Path = None) -> None:
    """
    Set up application logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: Format type ('json' or 'text')
        log_file: Optional log file path
    """
    log_level = log_level or settings.LOG_LEVEL
    log_format = log_format or settings.LOG_FORMAT
    
    # Ensure logs directory exists
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging_config = {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'json': {
                '()': JSONFormatter
            },
            'text': {
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'datefmt': '%Y-%m-%d %H:%M:%S'
            },
            'detailed': {
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(module)s:%(funcName)s:%(lineno)d - %(message)s',
                'datefmt': '%Y-%m-%d %H:%M:%S'
            }
        },
        'handlers': {
            'console': {
                'class': 'logging.StreamHandler',
                'level': log_level,
                'formatter': log_format if log_format in ['json', 'text', 'detailed'] else 'text',
                'stream': sys.stdout
            }
        },
        'loggers': {
            '': {  # Root logger
                'handlers': ['console'],
                'level': log_level,
                'propagate': False
            },
            'src': {  # Application logger
                'handlers': ['console'],
                'level': log_level,
                'propagate': False
            },
            'uvicorn': {
                'handlers': ['console'],
                'level': 'INFO',
                'propagate': False
            },
            'fastapi': {
                'handlers': ['console'],
                'level': 'INFO',
                'propagate': False
            }
        }
    }
    
    # Add file handler if log file is specified
    if log_file:
        logging_config['handlers']['file'] = {
            'class': 'logging.handlers.RotatingFileHandler',
            'filename': str(log_file),
            'maxBytes': 10 * 1024 * 1024,  # 10MB
            'backupCount': 5,
            'level': log_level,
            'formatter': log_format if log_format in ['json', 'text', 'detailed'] else 'json'
        }
        
        # Add file handler to all loggers
        for logger_name in logging_config['loggers']:
            logging_config['loggers'][logger_name]['handlers'].append('file')
    
    logging.config.dictConfig(logging_config)


class ChurnLogger:
    """Application-specific logger with context management."""
    
    def __init__(self, name: str):
        self.logger = logging.getLogger(name)
        self.context: Dict[str, Any] = {}
    
    def set_context(self, **kwargs):
        """Set logging context that will be included in all log messages."""
        self.context.update(kwargs)
    
    def clear_context(self):
        """Clear logging context.""" 
        self.context = {}
    
    def _log_with_context(self, level: int, message: str, **kwargs):
        """Log message with context."""
        extra = {**self.context, **kwargs}
        self.logger.log(level, message, extra=extra)
    
    def debug(self, message: str, **kwargs):
        """Log debug message with context."""
        self._log_with_context(logging.DEBUG, message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """Log info message with context."""
        self._log_with_context(logging.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message with context."""
        self._log_with_context(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message with context."""
        self._log_with_context(logging.ERROR, message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message with context."""
        self._log_with_context(logging.CRITICAL, message, **kwargs)
    
    def exception(self, message: str, **kwargs):
        """Log exception with context."""
        extra = {**self.context, **kwargs}
        self.logger.exception(message, extra=extra)


def get_logger(name: str) -> ChurnLogger:
    """Get application logger with context support."""
    return ChurnLogger(name)


class LoggingContextManager:
    """Context manager for temporary logging context."""
    
    def __init__(self, logger: ChurnLogger, **context):
        self.logger = logger
        self.context = context
        self.original_context = {}
    
    def __enter__(self):
        # Save original context
        self.original_context = self.logger.context.copy()
        # Set new context
        self.logger.set_context(**self.context)
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore original context
        self.logger.context = self.original_context


def log_function_call(logger: ChurnLogger):
    """Decorator to log function calls with parameters and execution time."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            import time
            import inspect
            
            # Get function signature
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()
            
            # Filter out sensitive parameters
            safe_args = {}
            for param_name, value in bound_args.arguments.items():
                if any(sensitive in param_name.lower() for sensitive in ['password', 'token', 'key', 'secret']):
                    safe_args[param_name] = '***REDACTED***'
                else:
                    safe_args[param_name] = str(value)[:100] + '...' if len(str(value)) > 100 else value
            
            start_time = time.time()
            
            logger.info(
                f"Function {func.__name__} called",
                function=func.__name__,
                parameters=safe_args,
                module=func.__module__
            )
            
            try:
                result = func(*args, **kwargs)
                execution_time = time.time() - start_time
                
                logger.info(
                    f"Function {func.__name__} completed successfully",
                    function=func.__name__,
                    execution_time_ms=execution_time * 1000,
                    module=func.__module__
                )
                
                return result
                
            except Exception as e:
                execution_time = time.time() - start_time
                
                logger.error(
                    f"Function {func.__name__} failed",
                    function=func.__name__,
                    execution_time_ms=execution_time * 1000,
                    error_type=type(e).__name__,
                    error_message=str(e),
                    module=func.__module__
                )
                raise
        
        return wrapper
    return decorator


# Performance monitoring
class PerformanceMonitor:
    """Monitor and log performance metrics."""
    
    def __init__(self, logger: ChurnLogger):
        self.logger = logger
        self.metrics = {}
    
    def start_timer(self, name: str):
        """Start a performance timer."""
        import time
        self.metrics[name] = {'start_time': time.time()}
    
    def end_timer(self, name: str, **context):
        """End a performance timer and log the result."""
        import time
        if name not in self.metrics:
            self.logger.warning(f"Timer {name} not found")
            return
        
        end_time = time.time()
        duration = end_time - self.metrics[name]['start_time']
        
        self.logger.info(
            f"Performance metric: {name}",
            metric_name=name,
            duration_ms=duration * 1000,
            **context
        )
        
        # Clean up
        del self.metrics[name]
    
    def log_metric(self, name: str, value: float, unit: str = None, **context):
        """Log a custom metric."""
        self.logger.info(
            f"Metric: {name} = {value}",
            metric_name=name,
            metric_value=value,
            metric_unit=unit,
            **context
        )


if __name__ == "__main__":
    # Demo logging setup
    setup_logging(log_level='DEBUG', log_format='json')
    
    logger = get_logger(__name__)
    
    # Test basic logging
    logger.info("Application starting")
    logger.set_context(user_id="test_user", session_id="test_session")
    logger.info("User logged in")
    
    # Test context manager
    with LoggingContextManager(logger, operation="batch_prediction", batch_id="batch_123"):
        logger.info("Processing batch")
        logger.warning("Low confidence prediction")
    
    # Test performance monitoring
    perf_monitor = PerformanceMonitor(logger)
    perf_monitor.start_timer("data_processing")
    import time
    time.sleep(0.1)  # Simulate work
    perf_monitor.end_timer("data_processing", records_processed=1000)
    
    logger.info("Demo complete")