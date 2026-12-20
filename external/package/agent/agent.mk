################################################################################
#
# agent
#
################################################################################

AGENT_VERSION = main
AGENT_SITE = https://github.com/MadRoboticist/embedded-adaptive-llm-bot
AGENT_SITE_METHOD = git
AGENT_LICENSE = MIT
AGENT_LICENSE_FILES = LICENSE

AGENT_DEPENDENCIES = python3

define AGENT_INSTALL_TARGET_CMDS
	$(INSTALL) -d $(TARGET_DIR)/opt/agent
	cp -a $(@D)/* $(TARGET_DIR)/opt/agent/
	# Minimal launcher
	$(INSTALL) -D -m 0755 $(AGENT_PKGDIR)/S99agent $(TARGET_DIR)/etc/init.d/S99agent
endef

$(eval $(generic-package))
