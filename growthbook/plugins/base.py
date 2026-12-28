from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Union, cast
import logging

if TYPE_CHECKING:
    from ..growthbook import GrowthBook
    from ..growthbook_client import GrowthBookClient

    # The client object handed to plugin hooks. The two clients have different
    # surfaces (e.g. only the sync GrowthBook has get/set_attributes), so
    # plugins must narrow before using client-specific members. GrowthBook[Any]
    # because a plugin is handed clients of any attributes type.
    GrowthBookInstance = Union[GrowthBook[Any], GrowthBookClient]
else:
    # Runtime placeholder: the precise union above would need runtime imports
    # of both client modules (circular). Checkers only ever see the branch
    # above; runtime introspection (e.g. get_type_hints) sees Any here.
    GrowthBookInstance = Any

logger = logging.getLogger(__name__)


class GrowthBookPlugin(ABC):
    """
    Base class for all GrowthBook plugins.
    
    Plugins extend GrowthBook functionality by adding auto-attributes,
    tracking capabilities, or other enhancements.
    
    Lifecycle:
    1. Plugin is instantiated with configuration options
    2. initialize(gb_instance) is called when GrowthBook is created
    3. Plugin enhances GrowthBook functionality
    4. cleanup() is called when GrowthBook.destroy() is called
    """
    
    def __init__(self, **options: Any) -> None:
        """Initialize plugin with configuration options."""
        self.options = options
        self._initialized = False
        self._gb_instance: Optional["GrowthBookInstance"] = None
        self.logger = logging.getLogger(f"{self.__class__.__module__}.{self.__class__.__name__}")
    
    @abstractmethod
    def initialize(self, gb_instance: "GrowthBookInstance") -> None:
        """
        Initialize the plugin with a GrowthBook instance.
        
        This method is called automatically when the GrowthBook instance
        is created. Use this to set up the plugin functionality.
        
        Args:
            gb_instance: The GrowthBook instance to enhance
        """
        pass
    
    def cleanup(self) -> None:
        """
        Cleanup plugin resources when GrowthBook instance is destroyed.
        
        Override this method if your plugin needs to:
        - Close network connections
        - Cancel timers/threads
        - Flush pending data
        - Release resources
        
        Default implementation does nothing.
        """
        self.logger.debug(f"Cleaning up plugin {self.__class__.__name__}")
        self._gb_instance = None
    
    def is_initialized(self) -> bool:
        """Check if plugin has been initialized."""
        return self._initialized
    
    def _set_initialized(self, gb_instance: "GrowthBookInstance") -> None:
        """Mark plugin as initialized and store GrowthBook reference."""
        self._initialized = True
        self._gb_instance = gb_instance
        self.logger.debug(f"Plugin {self.__class__.__name__} initialized successfully")
    
    def _get_option(self, key: str, default: Any = None) -> Any:
        """Get a configuration option with optional default."""
        return self.options.get(key, default)
    
    def _merge_attributes(self, new_attributes: Dict[str, Any]) -> None:
        """
        Helper method to merge new attributes with existing ones.
        
        Args:
            new_attributes: Dictionary of attributes to add/update
        """
        if not self._gb_instance:
            self.logger.warning("Cannot merge attributes - plugin not initialized")
            return

        # Attribute merging only exists on the sync client; calling this with a
        # GrowthBookClient raises AttributeError, same as it always has.
        gb = cast("GrowthBook", self._gb_instance)
        current_attributes = gb.get_attributes()
        merged_attributes = {**new_attributes, **current_attributes}  # Existing attrs take precedence
        gb.set_attributes(merged_attributes)
        
        self.logger.debug(f"Merged {len(new_attributes)} attributes: {list(new_attributes.keys())}")
    
    def _safe_execute(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """
        Safely execute a function, logging any exceptions.
        
        Args:
            func: Function to execute
            *args, **kwargs: Arguments to pass to function
            
        Returns:
            Function result or None if exception occurred
        """
        try:
            return func(*args, **kwargs)
        except Exception as e:
            callback_name = getattr(func, "__name__", type(func).__name__)
            self.logger.error("Error in %s: %s", callback_name, e)
            return None


# What the clients accept in their plugin lists: a GrowthBookPlugin instance,
# or a bare callable invoked with the client instance. Defined at runtime
# (below the class, so no forward ref remains) so get_type_hints(Options) and
# user annotations can resolve it.
PluginLike = Union[GrowthBookPlugin, Callable[[GrowthBookInstance], None]]