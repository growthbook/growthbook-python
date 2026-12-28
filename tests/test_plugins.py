#!/usr/bin/env python3
"""
Plugin Tests for GrowthBook Python SDK

- RequestContextPlugin with mocked HTTP request context
- GrowthBookTrackingPlugin functionality
"""

import asyncio
import json
import pytest
import threading
import unittest
from datetime import datetime
from decimal import Decimal
from unittest.mock import patch, MagicMock
from uuid import UUID
from growthbook import (
    GrowthBook, 
    Experiment,
    request_context_plugin, 
    client_side_attributes,
    growthbook_tracking_plugin,
    GrowthBookTrackingPlugin
)
from growthbook.plugins.request_context import set_request_context, clear_request_context


class MockQueryDict(dict):
    """Django stores lists internally but items() exposes the last value."""

    def items(self):
        return ((key, values[-1]) for key, values in super().items())


class MockDjangoRequest:
    """Mock Django-style request object."""
    
    def __init__(self):
        self.META = {
            # Proper Safari on iOS User-Agent that contains "Safari"
            'HTTP_USER_AGENT': 'Mozilla/5.0 (iPhone; CPU iPhone OS 14_7_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/14.1.2 Mobile/15E148 Safari/604.1',
            'HTTP_REFERER': 'https://google.com',
            'REMOTE_ADDR': '192.168.1.100'
        }
        self.GET = MockQueryDict({
            'utm_source': ['google'],
            'utm_campaign': ['summer2023']
        })
        self.user = MagicMock()
        self.user.id = 12345
        self.user.is_authenticated = True

    def build_absolute_uri(self):
        return 'https://example.com/dashboard?utm_source=google&utm_campaign=summer2023'


class TestRequestContextPlugin(unittest.TestCase):
    """Test RequestContextPlugin functionality."""
    
    def setUp(self):
        """Clear request context before each test."""
        clear_request_context()
    
    def tearDown(self):
        """Clear request context after each test."""
        clear_request_context()
    
    def test_request_context_extraction_with_mock(self):
        """Test actual request context extraction with mocked HTTP request."""
        # Create a mock request object
        mock_request = MockDjangoRequest()
        
        # Set request context using the middleware pattern
        set_request_context(mock_request)
        
        plugin = request_context_plugin(
            extract_utm=True,
            extract_user_agent=True
        )
        
        gb = GrowthBook(plugins=[plugin])
        
        # Verify extracted attributes
        attrs = gb.get_attributes()
        
        # Should extract UTM parameters
        self.assertEqual(attrs.get('utmSource'), 'google')
        self.assertEqual(attrs.get('utmCampaign'), 'summer2023')
        
        # Should detect mobile device from User-Agent
        self.assertEqual(attrs.get('deviceType'), 'mobile')
        self.assertEqual(attrs.get('browser'), 'safari')
        
        # Should include server context
        self.assertIn('server_timestamp', attrs)
        self.assertEqual(attrs.get('sdk_context'), 'server')
        
        # Should extract user ID
        self.assertEqual(attrs.get('id'), '12345')
        
        gb.destroy()
    
    def test_django_repeated_utm_parameters_use_last_value_for_targeting(self):
        request = MockDjangoRequest()
        request.GET['utm_source'] = ['facebook', 'google']
        request.GET['utm_medium'] = ['']
        original = {key: values[:] for key, values in dict(request.GET).items()}
        plugin = request_context_plugin(request_extractor=lambda: request)
        gb = GrowthBook(
            features={
                'campaign': {
                    'defaultValue': False,
                    'rules': [{'condition': {'utmSource': 'google'}, 'force': True}],
                }
            },
            plugins=[plugin],
        )
        try:
            self.assertEqual(gb.get_attributes()['utmSource'], 'google')
            self.assertNotIn('utmMedium', gb.get_attributes())
            self.assertTrue(gb.is_on('campaign'))
            self.assertEqual(dict(request.GET), original)
        finally:
            gb.destroy()

    def test_client_side_attributes_override(self):
        """Test that client-side attributes override auto-detected values."""
        mock_request = MockDjangoRequest()
        
        # Manual client-side attributes that override detection
        client_attrs = client_side_attributes(
            deviceType="desktop",  # Override mobile detection
            pageTitle="Dashboard",
            customData="test_value"
        )
        
        # Set request context using middleware pattern
        set_request_context(mock_request)
        
        plugin = request_context_plugin(
            client_side_attributes=client_attrs,
            extract_user_agent=True
        )
        
        gb = GrowthBook(plugins=[plugin])
        attrs = gb.get_attributes()
        
        # Client-side attributes should take precedence
        self.assertEqual(attrs.get('deviceType'), 'desktop')  # Override
        self.assertEqual(attrs.get('pageTitle'), 'Dashboard')  # Manual only
        self.assertEqual(attrs.get('customData'), 'test_value')
        
        # But other UA info should still be detected
        self.assertEqual(attrs.get('browser'), 'safari')
        
        gb.destroy()
    
    def test_no_request_context_fallback(self):
        """Test plugin behavior when no request context is available."""
        # Plugin should still work with manual client-side attributes
        client_attrs = client_side_attributes(
            pageTitle="Offline Test",
            deviceType="mobile"
        )
        
        # No request context set - plugin should detect no request context
        plugin = request_context_plugin(client_side_attributes=client_attrs)
        gb = GrowthBook(plugins=[plugin])
        
        attrs = gb.get_attributes()
        
        # Should have manual attributes
        self.assertEqual(attrs.get('pageTitle'), 'Offline Test')
        self.assertEqual(attrs.get('deviceType'), 'mobile')
        
        # Should not have request-extracted attributes
        self.assertNotIn('utmSource', attrs)
        self.assertNotIn('userAgent', attrs)
        
        # Should still have server context
        self.assertIn('server_timestamp', attrs)
        
        gb.destroy()

    def test_middleware_pattern_usage(self):
        """Test the recommended middleware pattern usage."""
        # Simulate middleware setting request context
        request_data = {
            'url': 'https://example.com/page?utm_source=facebook',
            'query_params': {'utm_source': 'facebook', 'utm_medium': 'social'},
            'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/91.0',
            'user_id': 'user-789'
        }
        
        set_request_context(request_data)
        
        gb = GrowthBook(plugins=[request_context_plugin()])
        attrs = gb.get_attributes()
        
        # Should extract data from middleware-set context
        self.assertEqual(attrs.get('utmSource'), 'facebook')
        self.assertEqual(attrs.get('utmMedium'), 'social')
        self.assertEqual(attrs.get('browser'), 'chrome')
        self.assertEqual(attrs.get('deviceType'), 'desktop')
        self.assertEqual(attrs.get('id'), 'user-789')
        
        gb.destroy()


class TestTrackingPlugin(unittest.TestCase):
    """Test GrowthBookTrackingPlugin functionality."""
    
    def test_experiment_tracking_with_callback(self):
        """Test that tracking plugin calls callback when experiments run."""
        tracked_experiments = []
        
        def track_callback(experiment, result, user_context):
            tracked_experiments.append({
                'key': experiment.key,
                'value': result.value,
                'inExperiment': result.inExperiment,
                'user_context': user_context
            })
        
        gb = GrowthBook(
            attributes={"id": "test-user"},
            plugins=[
                growthbook_tracking_plugin(
                    ingestor_host="https://test.growthbook.io",
                    additional_callback=track_callback
                )
            ]
        )
        
        # Run experiment
        result = gb.run(Experiment(
            key="simple-test",
            variations=["control", "treatment"],
            coverage=1.0,
            weights=[0.5, 0.5]
        ))
        
        # Verify experiment worked and was tracked
        self.assertTrue(result.inExperiment)
        self.assertIn(result.value, ["control", "treatment"])
        self.assertEqual(len(tracked_experiments), 1)
        self.assertEqual(tracked_experiments[0]['key'], 'simple-test')
        
        gb.destroy()
    
    def test_feature_tracking_with_callback(self):
        """Test that tracking plugin calls callback for feature evaluations."""
        tracked_features = []
        
        # Custom tracking callback to capture feature evaluations
        original_track_feature = GrowthBookTrackingPlugin._track_feature_evaluated
        
        def mock_track_feature(self, feature_key, result, gb_instance):
            tracked_features.append({
                'key': feature_key,
                'value': result.value,
                'source': result.source
            })
            # Call original if needed
            original_track_feature(self, feature_key, result, gb_instance)
        
        with patch.object(GrowthBookTrackingPlugin, '_track_feature_evaluated', mock_track_feature):
            gb = GrowthBook(
                plugins=[growthbook_tracking_plugin(ingestor_host="https://test.growthbook.io")]
            )
            
            # Set up and evaluate features
            gb.set_features({
                "test-flag": {"defaultValue": True},
                "test-string": {"defaultValue": "hello"}
            })
            
            result1 = gb.is_on("test-flag")
            result2 = gb.get_feature_value("test-string", "default")
            
            # Verify results
            self.assertTrue(result1)
            self.assertEqual(result2, "hello")
            
            # Verify tracking was called
            self.assertEqual(len(tracked_features), 2)
            
            flag_track = next(f for f in tracked_features if f['key'] == 'test-flag')
            string_track = next(f for f in tracked_features if f['key'] == 'test-string')
            
            self.assertEqual(flag_track['value'], True)
            self.assertEqual(string_track['value'], 'hello')
            
            gb.destroy()


class TestGrowthBookClientPlugins(unittest.TestCase):
    """Test plugin integration with GrowthBookClient (async client)."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.tracked_events = []
        
    def tearDown(self):
        """Clean up after tests."""
        self.tracked_events.clear()
        # Clear request context
        clear_request_context()
    
    def test_plugins_work_with_both_client_types(self):
        """Test that plugins work with both legacy GrowthBook and async GrowthBookClient."""
        import asyncio
        from unittest.mock import patch, AsyncMock
        from growthbook.growthbook_client import GrowthBookClient
        from growthbook.common_types import Options, Experiment, UserContext
        from growthbook import GrowthBook
        
        # Set up request context for testing
        mock_request = MockDjangoRequest()
        set_request_context(mock_request)
        
        async def test_async_client():
            """Test with async GrowthBookClient."""
            tracked_events = []
            
            def track_callback(experiment, result, user_context):
                tracked_events.append({
                    'client_type': 'async',
                    'experiment_key': experiment.key,
                    'result_value': result.value,
                    'user_id': user_context.attributes.get('id') if user_context else None
                })
            
            # Create plugins
            tracking_plugin = growthbook_tracking_plugin(
                ingestor_host="https://test.growthbook.io",
                additional_callback=track_callback,
                batch_size=1
            )
            
            context_plugin = request_context_plugin(
                extract_utm=True,
                extract_user_agent=True
            )
            
            # Create async client with plugins
            client = GrowthBookClient(
                Options(
                    api_host="https://cdn.growthbook.io",
                    client_key="test-key",
                    tracking_plugins=[context_plugin, tracking_plugin]
                )
            )
            
            try:
                # Verify plugins initialized
                self.assertEqual(len(client._initialized_plugins), 2)
                self.assertTrue(tracking_plugin.is_initialized())
                self.assertTrue(context_plugin.is_initialized())
                
                # Verify context plugin extracted attributes (stored for async client)
                extracted_attrs = context_plugin.get_extracted_attributes()
                self.assertIn('utmSource', extracted_attrs)
                self.assertEqual(extracted_attrs['utmSource'], 'google')
                
                with patch('growthbook.FeatureRepository.load_features_async', 
                          new_callable=AsyncMock, return_value={"features": {}, "savedGroups": {}}), \
                     patch('growthbook.growthbook_client.EnhancedFeatureRepository.start_feature_refresh',
                          new_callable=AsyncMock), \
                     patch('growthbook.growthbook_client.EnhancedFeatureRepository.stop_refresh',
                          new_callable=AsyncMock), \
                     patch('requests.post') as mock_post:
                    
                    mock_post.return_value.status_code = 200
                    
                    await client.initialize()
                    
                    # Run experiment
                    exp = Experiment(key="dual-client-test", variations=[0, 1])
                    user_context = UserContext(attributes={"id": "async-user"})
                    
                    result = await client.run(exp, user_context)
                    await asyncio.sleep(0.1)  # Wait for async tracking
                    
                    # Verify tracking worked
                    self.assertEqual(len(tracked_events), 1)
                    self.assertEqual(tracked_events[0]['client_type'], 'async')
                    self.assertEqual(tracked_events[0]['experiment_key'], 'dual-client-test')
                    
            finally:
                await client.close()
            
            return tracked_events
        
        def test_legacy_client():
            """Test with legacy GrowthBook client."""
            tracked_events = []
            
            def track_callback(experiment, result, user_context):
                tracked_events.append({
                    'client_type': 'legacy',
                    'experiment_key': experiment.key,
                    'result_value': result.value,
                    'user_id': user_context.attributes.get('id') if user_context else None
                })
            
            # Create plugins (same instances can be reused)
            tracking_plugin = growthbook_tracking_plugin(
                ingestor_host="https://test.growthbook.io",
                additional_callback=track_callback,
                batch_size=1
            )
            
            context_plugin = request_context_plugin(
                extract_utm=True,
                extract_user_agent=True
            )
            
            # Create legacy client with plugins
            gb = GrowthBook(
                attributes={"id": "legacy-user"},
                plugins=[context_plugin, tracking_plugin]
            )
            
            try:
                # Verify plugins initialized
                self.assertTrue(tracking_plugin.is_initialized())
                self.assertTrue(context_plugin.is_initialized())
                
                # Verify context plugin set attributes on legacy client
                attrs = gb.get_attributes()
                self.assertIn('utmSource', attrs)
                self.assertEqual(attrs['utmSource'], 'google')
                self.assertEqual(attrs['id'], 'legacy-user')  # Original should be preserved
                
                with patch('requests.post') as mock_post:
                    mock_post.return_value.status_code = 200
                    
                    # Run experiment
                    exp = Experiment(key="dual-client-test", variations=[0, 1])
                    result = gb.run(exp)
                    
                    # Verify tracking worked
                    self.assertEqual(len(tracked_events), 1)
                    self.assertEqual(tracked_events[0]['client_type'], 'legacy')
                    self.assertEqual(tracked_events[0]['experiment_key'], 'dual-client-test')
                    
            finally:
                gb.destroy()
            
            return tracked_events
        
        # Test both client types
        async_events = asyncio.run(test_async_client())
        legacy_events = test_legacy_client()
        
        # Verify both worked
        self.assertEqual(len(async_events), 1)
        self.assertEqual(len(legacy_events), 1)
        self.assertEqual(async_events[0]['client_type'], 'async')
        self.assertEqual(legacy_events[0]['client_type'], 'legacy')
        
        # Clean up request context
        clear_request_context()


class TestLogEvent(unittest.TestCase):
    """Tests for gb.log_event() and GrowthBookClient.log_event()."""

    # ------------------------------------------------------------------
    # Sync GrowthBook
    # ------------------------------------------------------------------

    def test_log_event_warns_without_plugin(self):
        """log_event should warn and do nothing when no event logger is set."""
        gb = GrowthBook(attributes={"id": "u1"})
        with self.assertLogs("growthbook", level="WARNING") as cm:
            gb.log_event("page_view", {"path": "/home"})
        self.assertTrue(any("no event logger" in msg.lower() for msg in cm.output))
        gb.destroy()

    def test_set_event_logger_called_on_log_event(self):
        """set_event_logger registers a callable invoked by log_event."""
        received = []

        def my_logger(event_name, properties, user_context):
            received.append((event_name, properties, user_context))

        gb = GrowthBook(attributes={"id": "u1"})
        gb.set_event_logger(my_logger)
        gb.log_event("button_clicked", {"button": "cta"})

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0][0], "button_clicked")
        self.assertEqual(received[0][1], {"button": "cta"})
        gb.destroy()

    def test_log_event_with_plugin_sends_correct_payload(self):
        """Plugin wires the event logger; log_event triggers an ingestor POST."""
        posted = []
        sent = threading.Event()

        def fake_post(url, data, headers, timeout):
            posted.append({"url": url, "body": json.loads(data), "headers": headers})
            sent.set()
            response = MagicMock()
            response.status_code = 200
            return response

        with patch("requests.post", side_effect=fake_post):
            gb = GrowthBook(
                attributes={"id": "user-42", "user_id": "u42"},
                client_key="sdk-test-key",
                plugins=[
                    growthbook_tracking_plugin(
                        ingestor_host="https://us-east-1.gb-ingest.com",
                        batch_size=1,  # flush immediately
                    )
                ],
            )
            gb.log_event("checkout_started", {"cart_value": 99})
            # The POST runs on a daemon thread; wait for it while requests.post is still patched
            self.assertTrue(sent.wait(timeout=2), "tracking did not send events")

        self.assertEqual(len(posted), 1, "Expected exactly one POST")
        url = posted[0]["url"]
        self.assertIn("/track", url)
        self.assertIn("client_key=sdk-test-key", url)

        body = posted[0]["body"]
        self.assertIsInstance(body, list)
        self.assertEqual(len(body), 1)

        event = body[0]
        self.assertEqual(event["event_name"], "checkout_started")
        self.assertEqual(event["properties_json"], {"cart_value": 99})
        self.assertEqual(event["sdk_language"], "python")
        self.assertEqual(event["user_id"], "u42")
        self.assertEqual(event["device_id"], "user-42")  # falls back to "id"

        # UTM and other top-level attrs should NOT appear in context_json
        self.assertNotIn("user_id", event["context_json"])

        self.assertEqual(posted[0]["headers"]["Content-Type"], "text/plain")
        gb.destroy()

    def test_default_ingestor_host_is_us_east_1(self):
        """Without ingestor_host, events go to the us-east-1 ingest host."""
        posted = []
        sent = threading.Event()

        def fake_post(url, data, headers, timeout):
            posted.append(url)
            sent.set()
            response = MagicMock()
            response.status_code = 200
            return response

        with patch("requests.post", side_effect=fake_post):
            gb = GrowthBook(
                attributes={"id": "user-42"},
                client_key="sdk-test-key",
                plugins=[growthbook_tracking_plugin(batch_size=1)],
            )
            gb.log_event("checkout_started", {})
            # The POST runs on a daemon thread; wait for it while requests.post is still patched
            self.assertTrue(sent.wait(timeout=2), "tracking did not send events")

        self.assertEqual(posted, ["https://us-east-1.gb-ingest.com/track?client_key=sdk-test-key"])
        gb.destroy()

    def test_log_event_empty_properties(self):
        """log_event works with no properties argument."""
        received = []

        def my_logger(event_name, properties, user_context):
            received.append(properties)

        gb = GrowthBook(attributes={"id": "u1"})
        gb.set_event_logger(my_logger)
        gb.log_event("page_view")

        self.assertEqual(received[0], {})
        gb.destroy()

    def test_event_logger_cleared_on_destroy(self):
        """Event logger reference is cleared when GrowthBook is destroyed."""
        gb = GrowthBook(attributes={"id": "u1"})
        gb.set_event_logger(lambda *a: None)
        self.assertIsNotNone(gb._event_logger)
        gb.destroy()
        self.assertIsNone(gb._event_logger)

    def test_log_event_uses_current_attributes_after_set_attributes(self):
        """log_event must reflect the latest attributes, not the ones from __init__.

        set_attributes() replaces self._attributes but _user_ctx.attributes still
        points to the old dict until _get_eval_context() syncs it. log_event must
        perform the same sync so callers always see current state.
        """
        received = []

        def my_logger(event_name, properties, user_context):
            received.append(dict(user_context.attributes))

        gb = GrowthBook(attributes={"id": "old-user"})
        gb.set_event_logger(my_logger)

        gb.set_attributes({"id": "new-user"})
        gb.log_event("page_view")

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]["id"], "new-user")

    # ------------------------------------------------------------------
    # Async GrowthBookClient
    # ------------------------------------------------------------------

    def test_async_client_log_event_warns_without_plugin(self):
        """GrowthBookClient.log_event warns when no event logger is configured."""
        import asyncio
        from growthbook.growthbook_client import GrowthBookClient
        from growthbook.common_types import Options

        client = GrowthBookClient(Options(client_key="sdk-key"))

        async def run():
            with self.assertLogs("growthbook.growthbook_client", level="WARNING") as cm:
                await client.log_event("test_event")
            self.assertTrue(any("no event logger" in msg.lower() for msg in cm.output))

        asyncio.run(run())

    def test_async_client_set_event_logger_and_log_event(self):
        """GrowthBookClient.set_event_logger and log_event work together."""
        import asyncio
        from growthbook.growthbook_client import GrowthBookClient
        from growthbook.common_types import Options, UserContext

        received = []

        def sync_logger(event_name, properties, user_context):
            received.append((event_name, properties, user_context.attributes))

        client = GrowthBookClient(Options(client_key="sdk-key"))
        client.set_event_logger(sync_logger)

        async def run():
            ctx = UserContext(attributes={"id": "async-user"})
            await client.log_event("form_submitted", {"form": "signup"}, ctx)

        asyncio.run(run())

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0][0], "form_submitted")
        self.assertEqual(received[0][1], {"form": "signup"})
        self.assertEqual(received[0][2], {"id": "async-user"})

    def test_async_client_plugin_wires_event_logger(self):
        """Plugin initialised on GrowthBookClient registers an event logger."""
        from growthbook.growthbook_client import GrowthBookClient
        from growthbook.common_types import Options

        client = GrowthBookClient(
            Options(
                client_key="sdk-key",
                tracking_plugins=[
                    growthbook_tracking_plugin(ingestor_host="https://us-east-1.gb-ingest.com")
                ],
            )
        )
        # The plugin should have called set_event_logger
        self.assertIsNotNone(client.options.event_logger)

    # ------------------------------------------------------------------
    # Payload format helpers
    # ------------------------------------------------------------------

    def test_build_event_payload_attribute_splitting(self):
        """Known top-level attributes are promoted; others go into context_json."""
        from growthbook.plugins.growthbook_tracking import _build_event_payload

        attrs = {
            "user_id": "u1",
            "device_id": "d1",
            "page_id": "p1",
            "session_id": "s1",
            "utmSource": "google",
            "pageTitle": "Home",
            "custom_attr": "keep",
        }
        payload = _build_event_payload(
            event_name="test",
            properties={"k": "v"},
            attributes=attrs,
            url="https://example.com/",
            sdk_version="2.x.x",
        )

        self.assertEqual(payload["user_id"], "u1")
        self.assertEqual(payload["device_id"], "d1")
        self.assertEqual(payload["page_id"], "p1")
        self.assertEqual(payload["session_id"], "s1")
        self.assertEqual(payload["utm_source"], "google")
        self.assertEqual(payload["page_title"], "Home")
        self.assertEqual(payload["context_json"], {"custom_attr": "keep"})
        # Top-level attrs must not leak into context_json
        self.assertNotIn("user_id", payload["context_json"])
        self.assertNotIn("utmSource", payload["context_json"])

    def test_log_event_handler_snapshots_properties_and_context(self):
        """Mutating the caller's dicts after logging must not change the payload."""
        plugin = growthbook_tracking_plugin()
        events = []
        plugin._add_event_to_batch = events.append

        properties = {"plan": "free", "cart": {"total": 10}}
        attrs = {"id": "u1", "profile": {"tier": "basic"}}
        plugin._handle_log_event("e", properties, MagicMock(attributes=attrs, url=""))
        payload = events[0]

        properties["plan"] = "pro"
        properties["cart"]["total"] = 20
        attrs["profile"]["tier"] = "gold"

        self.assertEqual(payload["properties_json"], {"plan": "free", "cart": {"total": 10}})
        self.assertEqual(payload["context_json"], {"profile": {"tier": "basic"}})

    def test_queued_events_keep_properties_from_log_time(self):
        """A reused properties dict must not rewrite events already in the batch."""
        posted = []
        sent = threading.Event()

        def fake_post(url, data, headers, timeout):
            posted.extend(json.loads(data))
            sent.set()
            response = MagicMock()
            response.status_code = 200
            return response

        with patch("requests.post", side_effect=fake_post):
            gb = GrowthBook(
                client_key="sdk-test-key",
                plugins=[growthbook_tracking_plugin(batch_size=100, batch_timeout=3600)],
            )
            properties = {"plan": "free", "cart": {"total": 10}}
            gb.log_event("before_upgrade", properties)
            properties["plan"] = "pro"
            properties["cart"]["total"] = 20
            gb.log_event("after_upgrade", properties)
            gb.destroy()
            self.assertTrue(sent.wait(timeout=2), "tracking did not send events")

        by_name = {e["event_name"]: e["properties_json"] for e in posted}
        self.assertEqual(by_name["before_upgrade"], {"plan": "free", "cart": {"total": 10}})
        self.assertEqual(by_name["after_upgrade"], {"plan": "pro", "cart": {"total": 20}})

    def test_build_event_payload_device_id_fallback(self):
        """device_id falls back to anonymous_id then id."""
        from growthbook.plugins.growthbook_tracking import _build_event_payload

        payload = _build_event_payload("e", {}, {"anonymous_id": "anon-1"}, "", "x")
        self.assertEqual(payload["device_id"], "anon-1")

        payload2 = _build_event_payload("e", {}, {"id": "raw-id"}, "", "x")
        self.assertEqual(payload2["device_id"], "raw-id")

class TestExperimentEventContext(unittest.TestCase):
    """Experiment-viewed ingestor events must carry the exposure-time user
    context (the attributes used for bucketing/leaf routing), matching the JS
    plugin's use of userContext. The instance fallback only covers the sync
    client's legacy two-argument invocation."""

    def _make_plugin_and_events(self):
        from growthbook.plugins.growthbook_tracking import GrowthBookTrackingPlugin

        plugin = GrowthBookTrackingPlugin(ingestor_host="https://test.growthbook.io")
        events = []
        plugin._add_event_to_batch = events.append
        return plugin, events

    def _result_stub(self):
        return MagicMock(
            variationId=1, inExperiment=True, hashUsed=True,
            hashAttribute="id", hashValue="u1", key="1",
        )

    def test_event_uses_exposure_time_user_context(self):
        plugin, events = self._make_plugin_and_events()
        user_context = MagicMock(
            attributes={"id": "u1", "country": "US"}, url="https://app.example.com"
        )
        plugin._track_experiment_viewed(
            Experiment(key="exp", variations=[0, 1]), self._result_stub(), user_context
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["context_json"], {"country": "US"})
        self.assertEqual(events[0]["device_id"], "u1")
        self.assertEqual(events[0]["url"], "https://app.example.com")

    def test_event_falls_back_to_instance_attributes(self):
        plugin, events = self._make_plugin_and_events()
        plugin._gb_instance = MagicMock(
            _attributes={"id": "u2"}, _url="https://legacy.example.com"
        )
        plugin._track_experiment_viewed(
            Experiment(key="exp", variations=[0, 1]), self._result_stub(), None
        )
        self.assertEqual(events[0]["device_id"], "u2")
        self.assertEqual(events[0]["url"], "https://legacy.example.com")


class TestUnserializableEvents(unittest.TestCase):
    """An event that cannot be JSON-serialized is dropped and logged, never
    the batch it was queued with."""

    LOGGER = "growthbook.plugins.growthbook_tracking.GrowthBookTrackingPlugin"

    def _flush(self, plugin):
        """Send the plugin's queued batch on this thread; return the POSTed bodies."""
        with patch("requests.post", return_value=MagicMock(status_code=200)) as post:
            events, plugin._event_batch = plugin._event_batch, []
            plugin._send_events(events)
        return [call.kwargs["data"] for call in post.call_args_list]

    def _event_names(self, bodies):
        self.assertEqual(len(bodies), 1, "Expected exactly one POST")
        return [event["event_name"] for event in json.loads(bodies[0])]

    def test_sync_client_drops_only_the_unserializable_event(self):
        bad_values = [
            datetime(2026, 1, 1),
            UUID("12345678-1234-5678-1234-567812345678"),
            Decimal("19.99"),
            {"a", "b"},
            float("nan"),
        ]
        for value in bad_values:
            with self.subTest(value=value):
                plugin = growthbook_tracking_plugin(batch_size=100, batch_timeout=600)
                gb = GrowthBook(
                    attributes={"id": "u1"}, client_key="sdk-key", plugins=[plugin]
                )
                gb.log_event("before", {"n": 1})
                gb.log_event("bad", {"value": value})
                gb.log_event("after", {"n": 2})

                with self.assertLogs(self.LOGGER, level="ERROR") as logs:
                    bodies = self._flush(plugin)

                self.assertEqual(self._event_names(bodies), ["before", "after"])
                self.assertEqual(len(logs.output), 1)
                self.assertIn("'bad'", logs.output[0])
                gb.destroy()

    def test_async_client_keeps_other_users_events(self):
        from growthbook.common_types import Options, UserContext
        from growthbook.growthbook_client import GrowthBookClient

        plugin = growthbook_tracking_plugin(batch_size=100, batch_timeout=600)
        client = GrowthBookClient(Options(client_key="sdk-key", tracking_plugins=[plugin]))
        experiment = Experiment(key="exp", variations=[0, 1])

        async def run():
            await client.set_features({})
            for attributes in (
                {"id": "u1"},
                {"id": "u2", "signed_up_at": datetime(2026, 1, 1)},
                {"id": "u3"},
            ):
                await client.run(experiment, UserContext(attributes=attributes))
            with self.assertLogs(self.LOGGER, level="ERROR"):
                bodies = self._flush(plugin)
            await client.close()
            return bodies

        bodies = asyncio.run(run())
        self.assertEqual(self._event_names(bodies), ["$$experiment_viewed"] * 2)
        self.assertEqual(
            [event["device_id"] for event in json.loads(bodies[0])], ["u1", "u3"]
        )

    def test_nothing_is_posted_when_every_event_is_dropped(self):
        plugin = growthbook_tracking_plugin(batch_size=100, batch_timeout=600)
        gb = GrowthBook(attributes={"id": "u1"}, client_key="sdk-key", plugins=[plugin])
        gb.log_event("bad", {"at": datetime(2026, 1, 1)})

        with self.assertLogs(self.LOGGER, level="ERROR"):
            self.assertEqual(self._flush(plugin), [])
        gb.destroy()

    def test_serializable_batch_body_is_unchanged(self):
        plugin = growthbook_tracking_plugin(batch_size=100, batch_timeout=600)
        gb = GrowthBook(attributes={"id": "u1"}, client_key="sdk-key", plugins=[plugin])
        gb.log_event("first", {"name": "José", "nested": {"n": [1, None]}})
        gb.log_event("second")
        expected = json.dumps(plugin._event_batch)

        self.assertEqual(self._flush(plugin), [expected])
        gb.destroy()


@pytest.mark.asyncio
@pytest.mark.parametrize("keyword_context", [False, True])
async def test_tracking_plugin_sends_async_client_events(keyword_context):
    import threading
    from growthbook.common_types import Options, UserContext
    from growthbook.growthbook_client import GrowthBookClient

    plugin = growthbook_tracking_plugin(batch_size=100, batch_timeout=600)
    client = GrowthBookClient(Options(client_key="sdk-key", tracking_plugins=[plugin]))
    sent = threading.Event()
    bodies = []

    def post(url, **kwargs):
        assert url.endswith("/track?client_key=sdk-key")
        bodies.extend(json.loads(kwargs["data"]))
        sent.set()
        return MagicMock(status_code=200)

    with patch("growthbook.plugins.growthbook_tracking.requests.post", side_effect=post):
        try:
            await client.set_features({"test": {"defaultValue": True}})
            user = UserContext(attributes={"id": "async-user"})
            if keyword_context:
                result = await client.eval_feature("test", user_context=user)
            else:
                result = await client.eval_feature("test", user)
            assert result.value is True
            experiment_result = await client.run(Experiment(key="experiment", variations=[0, 1]), user)
            assert experiment_result.inExperiment
            await client.log_event("custom", {"value": 1}, user)
            plugin._flush_events()
            assert await asyncio.to_thread(sent.wait, 2), "tracking did not send events"
            assert [body["event_name"] for body in bodies] == ["$$feature_evaluated", "$$experiment_viewed", "custom"]
            assert all(body["device_id"] == "async-user" for body in bodies)
        finally:
            await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("keyword_context", [False, True])
async def test_async_tracking_freezes_context_before_evaluation_await(keyword_context):
    from growthbook.common_types import Options, UserContext
    from growthbook.growthbook_client import GrowthBookClient

    plugin = growthbook_tracking_plugin(batch_size=100, batch_timeout=600)
    client = GrowthBookClient(Options(client_key="sdk-key", tracking_plugins=[plugin]))
    entered = asyncio.Event()
    resume = asyncio.Event()
    original_create_context = client.create_evaluation_context

    async def paused_context(*args, **kwargs):
        context = await original_create_context(*args, **kwargs)
        entered.set()
        await resume.wait()
        return context

    try:
        await client.set_features({"test": {"defaultValue": True}})
        user = UserContext(attributes={"id": "original", "nested": {"value": "before"}}, url="https://original.example")
        with patch.object(client, "create_evaluation_context", side_effect=paused_context):
            task = asyncio.create_task(
                client.eval_feature("test", user_context=user) if keyword_context else client.eval_feature("test", user)
            )
            await entered.wait()
            user.attributes["id"] = "changed"
            user.attributes["nested"]["value"] = "after"
            user.url = "https://changed.example"
            resume.set()
            assert (await task).value is True
        event = plugin._event_batch[0]
        assert event["device_id"] == "original"
        assert event["context_json"]["nested"] == {"value": "before"}
        assert event["url"] == "https://original.example"
    finally:
        # Discard the captured event so cleanup cannot send it to the network.
        with plugin._batch_lock:
            plugin._event_batch.clear()
        await client.close()


@pytest.mark.asyncio
async def test_async_tracking_snapshot_failure_does_not_break_evaluation():
    from types import SimpleNamespace
    from growthbook.common_types import Options
    from growthbook.growthbook_client import GrowthBookClient

    plugin = growthbook_tracking_plugin(batch_size=100, batch_timeout=600)
    client = GrowthBookClient(Options(client_key="sdk-key", tracking_plugins=[plugin]))
    try:
        await client.set_features({"test": {"defaultValue": True}})
        # Not a dataclass: dataclasses.replace() raises TypeError in the snapshot.
        user = SimpleNamespace(attributes={"id": "duck"}, url="https://duck.example")
        with patch.object(client, "create_evaluation_context", wraps=client.create_evaluation_context):
            result = await client.eval_feature("test", user_context=user)
        assert result.value is True
    finally:
        with plugin._batch_lock:
            plugin._event_batch.clear()
        await client.close()


@pytest.mark.parametrize(
    "attributes, expected",
    [
        (
            {"user_id": 456, "id": 123, "page_id": 10, "session_id": 20},
            ("456", "123", "10", "20"),
        ),
        (
            {"user_id": 456.0, "anonymous_id": 789.0},
            ("456", "789", None, None),
        ),
        (
            {"user_id": Decimal("456.0"), "device_id": Decimal("123")},
            ("456", "123", None, None),
        ),
        (
            {"device_id": 111, "anonymous_id": 222, "id": 333},
            (None, "111", None, None),
        ),
        (
            {"device_id": 0, "id": 123},
            (None, "123", None, None),
        ),
        (
            {"device_id": 0, "anonymous_id": "anon-1"},
            (None, "anon-1", None, None),
        ),
        (
            {"user_id": 0},
            (None, None, None, None),
        ),
        (
            {"device_id": float("nan"), "anonymous_id": 222},
            (None, "222", None, None),
        ),
        (
            {"device_id": True, "id": 123},
            (None, "123", None, None),
        ),
        (
            {"device_id": {}, "anonymous_id": "anon-1"},
            (None, "anon-1", None, None),
        ),
        (
            {"user_id": "456", "device_id": "dev-1"},
            ("456", "dev-1", None, None),
        ),
        (
            {"user_id": "", "device_id": None},
            ("", None, None, None),
        ),
        (
            {
                "user_id": True,
                "device_id": False,
                "id": {},
                "page_id": float("nan"),
                "session_id": float("inf"),
            },
            (None, None, None, None),
        ),
    ],
)
def test_tracking_payload_numeric_identifiers(attributes, expected):
    from growthbook.plugins.growthbook_tracking import _build_event_payload

    payload = _build_event_payload("test", {}, attributes, "", "0")
    assert (
        payload["user_id"],
        payload["device_id"],
        payload["page_id"],
        payload["session_id"],
    ) == expected


def test_tracking_plugin_sends_numeric_identifiers():
    plugin = growthbook_tracking_plugin(batch_size=100, batch_timeout=600)
    gb = GrowthBook(
        attributes={"user_id": 456, "id": 123.0},
        plugins=[plugin],
    )
    try:
        result = gb.run(
            Experiment(
                key="numeric-id-exp",
                variations=["control", "treatment"],
                coverage=1.0,
                weights=[0.5, 0.5],
            )
        )
        assert result.inExperiment
        assert len(plugin._event_batch) == 1
        event = plugin._event_batch[0]
        assert event["user_id"] == "456"
        assert event["device_id"] == "123"
    finally:
        with plugin._batch_lock:
            plugin._event_batch.clear()
        gb.destroy()


@pytest.mark.asyncio
async def test_async_log_event_keeps_properties_and_context_from_log_time():
    import threading
    from growthbook.common_types import Options, UserContext
    from growthbook.growthbook_client import GrowthBookClient

    plugin = growthbook_tracking_plugin(batch_size=100, batch_timeout=600)
    client = GrowthBookClient(Options(client_key="sdk-key", tracking_plugins=[plugin]))
    sent = threading.Event()
    bodies = []

    def post(url, **kwargs):
        bodies.extend(json.loads(kwargs["data"]))
        sent.set()
        return MagicMock(status_code=200)

    with patch("growthbook.plugins.growthbook_tracking.requests.post", side_effect=post):
        try:
            properties = {"plan": "free", "cart": {"total": 10}}
            user = UserContext(attributes={"id": "async-user", "profile": {"tier": "basic"}})
            await client.log_event("before_upgrade", properties, user)
            properties["plan"] = "pro"
            properties["cart"]["total"] = 20
            user.attributes["profile"]["tier"] = "gold"
            await client.log_event("after_upgrade", properties, user)
            plugin._flush_events()
            assert await asyncio.to_thread(sent.wait, 2), "tracking did not send events"
        finally:
            await client.close()

    by_name = {body["event_name"]: body for body in bodies}
    before, after = by_name["before_upgrade"], by_name["after_upgrade"]
    assert before["properties_json"] == {"plan": "free", "cart": {"total": 10}}
    assert before["context_json"] == {"profile": {"tier": "basic"}}
    assert after["properties_json"] == {"plan": "pro", "cart": {"total": 20}}
    assert after["context_json"] == {"profile": {"tier": "gold"}}
