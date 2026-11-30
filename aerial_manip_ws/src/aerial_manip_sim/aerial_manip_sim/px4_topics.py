"""PX4 uXRCE-DDS topic names: versioned messages get a _v<MESSAGE_VERSION> suffix (none for version 0), like
PX4's dds_topics.h.em. Deriving the name from px4_msgs keeps it right after a message version bump."""


def px4_topic(msg_cls, base):
    v = getattr(msg_cls, "MESSAGE_VERSION", 0)
    return f"{base}_v{v}" if v else base
